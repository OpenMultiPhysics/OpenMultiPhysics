//! Submodeling (cut-boundary displacement interpolation) for 2D solids.
//!
//! A coarse global model is solved first; a refined local model (submodel) of a region of interest
//! receives on its cut boundary the global displacements interpolated with the global element shape
//! functions at the cut-boundary node positions (Cormier, Smallwood, Sinclair & Meda 1999, "Aggressive submodelling of stress concentrations",
//! IJNME 46, 889–909). By Saint-Venant's principle the submodel stresses converge to those of a fine
//! global model when the cut boundary lies far enough from the concentration (typically ≥ 2–3 times
//! its characteristic size) and the global model resolves the displacement field there.
//!
//! Point location uses a uniform bin grid over element bounding boxes and Newton inversion of the
//! isoparametric map.

use super::elem2d::shape;
use super::mesh2d::Mesh2d;

/// Bin grid for locating points in a 2D mesh.
#[derive(Clone, Debug)]
pub struct PointLocator {
    lo: [f64; 2],
    cell: [f64; 2],
    nb: [usize; 2],
    bins: Vec<Vec<usize>>,
    bbox: Vec<[f64; 4]>,
}

impl PointLocator {
    pub fn new(mesh: &Mesh2d) -> PointLocator {
        let mut lo = [f64::MAX; 2];
        let mut hi = [f64::MIN; 2];
        let bbox: Vec<[f64; 4]> = mesh
            .elems
            .iter()
            .map(|e| {
                let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
                for &n in e {
                    let p = mesh.nodes[n];
                    b[0] = b[0].min(p[0]);
                    b[1] = b[1].min(p[1]);
                    b[2] = b[2].max(p[0]);
                    b[3] = b[3].max(p[1]);
                }
                lo = [lo[0].min(b[0]), lo[1].min(b[1])];
                hi = [hi[0].max(b[2]), hi[1].max(b[3])];
                b
            })
            .collect();
        let nside = ((mesh.elems.len() as f64).sqrt().ceil() as usize).max(1);
        let ext = [(hi[0] - lo[0]).max(1e-300), (hi[1] - lo[1]).max(1e-300)];
        let nb = [nside, nside];
        let cell = [ext[0] / nside as f64, ext[1] / nside as f64];
        let mut bins = vec![Vec::new(); nb[0] * nb[1]];
        let idx = |v: f64, r: usize| (((v - lo[r]) / cell[r]).floor().max(0.0) as usize).min(nb[r] - 1);
        for (e, b) in bbox.iter().enumerate() {
            for i in idx(b[0], 0)..=idx(b[2], 0) {
                for j in idx(b[1], 1)..=idx(b[3], 1) {
                    bins[j * nb[0] + i].push(e);
                }
            }
        }
        PointLocator { lo, cell, nb, bins, bbox }
    }

    /// Element containing `p` and the natural coordinates of `p` in it. Points within `tol` (m) outside
    /// the mesh are mapped to the closest element boundary point.
    pub fn locate(&self, mesh: &Mesh2d, p: [f64; 2], tol: f64) -> Option<(usize, [f64; 2])> {
        let idx = |v: f64, r: usize| (((v - self.lo[r]) / self.cell[r]).floor().max(0.0) as usize).min(self.nb[r] - 1);
        let (bi, bj) = (idx(p[0], 0), idx(p[1], 1));
        let mut best: Option<(usize, [f64; 2], f64)> = None;
        let i0 = bi.saturating_sub(1);
        let j0 = bj.saturating_sub(1);
        for j in j0..=(bj + 1).min(self.nb[1] - 1) {
            for i in i0..=(bi + 1).min(self.nb[0] - 1) {
                for &e in &self.bins[j * self.nb[0] + i] {
                    let b = self.bbox[e];
                    if p[0] < b[0] - tol || p[0] > b[2] + tol || p[1] < b[1] - tol || p[1] > b[3] + tol {
                        continue;
                    }
                    if let Some((xi, dist)) = inverse_map(mesh, e, p) {
                        if dist <= 0.0 {
                            return Some((e, xi));
                        }
                        if dist <= tol && best.is_none_or(|bb| dist < bb.2) {
                            best = Some((e, xi, dist));
                        }
                    }
                }
            }
        }
        best.map(|(e, xi, _)| (e, xi))
    }
}

/// Natural coordinates of `p` in element `e` (Newton on x(ξ) = p). Returns the coordinates clamped to
/// the reference square and the distance from `p` to the mapped clamped point (0 if inside).
pub fn inverse_map(mesh: &Mesh2d, e: usize, p: [f64; 2]) -> Option<([f64; 2], f64)> {
    let kind = mesh.kind;
    let nn = kind.n_nodes();
    let c: Vec<[f64; 2]> = mesh.elems[e].iter().map(|&n| mesh.nodes[n]).collect();
    let map = |xi: [f64; 2]| -> ([f64; 2], [[f64; 2]; 2]) {
        let (n, d) = shape(kind, xi[0], xi[1]);
        let mut x = [0.0f64; 2];
        let mut j = [[0.0f64; 2]; 2];
        for a in 0..nn {
            for r in 0..2 {
                x[r] += n[a] * c[a][r];
                for s in 0..2 {
                    j[r][s] += c[a][r] * d[a][s];
                }
            }
        }
        (x, j)
    };
    let mut xi = [0.0f64; 2];
    let size = c.iter().fold(0.0f64, |m, q| m.max((q[0] - c[0][0]).hypot(q[1] - c[0][1]))).max(1e-300);
    for _ in 0..50 {
        let (x, j) = map(xi);
        let r = [p[0] - x[0], p[1] - x[1]];
        let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
        if det.abs() < 1e-300 {
            break;
        }
        let dx = [(j[1][1] * r[0] - j[0][1] * r[1]) / det, (-j[1][0] * r[0] + j[0][0] * r[1]) / det];
        xi = [(xi[0] + dx[0]).clamp(-3.0, 3.0), (xi[1] + dx[1]).clamp(-3.0, 3.0)];
        if dx[0].abs().max(dx[1].abs()) < 1e-13 {
            break;
        }
    }
    let inside = xi[0].abs() <= 1.0 + 1e-9 && xi[1].abs() <= 1.0 + 1e-9;
    let xc = [xi[0].clamp(-1.0, 1.0), xi[1].clamp(-1.0, 1.0)];
    let (x, _) = map(xc);
    let dist = (x[0] - p[0]).hypot(x[1] - p[1]);
    if inside && dist <= 1e-9 * size { Some((xc, 0.0)) } else { Some((xc, dist.max(1e-300))) }
}

/// Interpolates a nodal field with `ncomp` components per node at natural coordinates `xi` of `e`.
pub fn interpolate(mesh: &Mesh2d, field: &[f64], ncomp: usize, e: usize, xi: [f64; 2]) -> Vec<f64> {
    let (n, _) = shape(mesh.kind, xi[0], xi[1]);
    let mut out = vec![0.0f64; ncomp];
    for (a, &node) in mesh.elems[e].iter().enumerate() {
        for (c, o) in out.iter_mut().enumerate() {
            *o += n[a] * field[ncomp * node + c];
        }
    }
    out
}

/// Prescribed displacements (dof, value) of the submodel cut-boundary nodes `cut` (indices into
/// `sub_nodes`) interpolated from the global displacement `u_global` (2 per node). `tol` (m): accepted
/// distance of cut nodes outside the global mesh (curved-boundary discretization).
pub fn cut_boundary_dirichlet(
    global: &Mesh2d,
    u_global: &[f64],
    sub_nodes: &[[f64; 2]],
    cut: &[usize],
    tol: f64,
) -> Result<Vec<(usize, f64)>, String> {
    let loc = PointLocator::new(global);
    let mut out = Vec::with_capacity(2 * cut.len());
    for &n in cut {
        let p = sub_nodes[n];
        let (e, xi) = loc.locate(global, p, tol).ok_or_else(|| {
            format!("cut-boundary node {n} at ({:.6e}, {:.6e}) lies outside the global mesh", p[0], p[1])
        })?;
        let u = interpolate(global, u_global, 2, e, xi);
        out.push((2 * n, u[0]));
        out.push((2 * n + 1, u[1]));
    }
    Ok(out)
}
