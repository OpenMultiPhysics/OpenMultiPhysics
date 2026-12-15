//! Quadrilateral meshes for 2D solids: 4-node bilinear (Q4) and 8-node serendipity (Q8) elements.
//!
//! Local node order: corners 0..3 counter-clockwise, then (Q8) mid-side nodes 4 (edge 0–1),
//! 5 (1–2), 6 (2–3), 7 (3–0). Local edge `e` runs from corner `e` to corner `(e + 1) % 4`.
//!
//! Generators:
//! * [`Mesh2d::tensor`]: structured mesh from x / y grid lines.
//! * [`Mesh2d::blended`]: O-grid between an inner and an outer curve, node(ρ, t) = (1 − ρ)·inner(t) +
//!   ρ·outer(t). With a point-like inner curve the first ring is made of collapsed quadrilaterals;
//!   with `quarter_point` the Q8 mid-side nodes on its radial edges move to the quarter points
//!   (Barsoum 1977, "Triangular quarter-point elements as elastic and perfectly-plastic crack tip
//!   elements", IJNME 11, 85–98), which reproduces the 1/√r strain singularity along every ray.

use std::collections::HashMap;

/// Element type.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElemKind {
    Q4,
    Q8,
}

impl ElemKind {
    /// Nodes per element.
    pub fn n_nodes(self) -> usize {
        match self {
            ElemKind::Q4 => 4,
            ElemKind::Q8 => 8,
        }
    }
}

/// A boundary edge: element, local edge index and its nodes [corner a, corner b, (mid)] in the
/// element's counter-clockwise order (the outward normal is to the right of a → b).
#[derive(Clone, Debug, PartialEq)]
pub struct Edge {
    pub elem: usize,
    pub local: usize,
    pub nodes: Vec<usize>,
}

/// Quadrilateral mesh with one element type and a material id per element.
#[derive(Clone, Debug)]
pub struct Mesh2d {
    pub kind: ElemKind,
    pub nodes: Vec<[f64; 2]>,
    pub elems: Vec<Vec<usize>>,
    pub mat: Vec<usize>,
}

/// Options of [`Mesh2d::blended`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BlendOptions {
    /// The inner curve is a single point (crack tip, disc centre): one node, collapsed first ring.
    pub collapse_inner: bool,
    /// Q8 only, with `collapse_inner`: quarter-point mid-side nodes on the radial edges of the first ring.
    pub quarter_point: bool,
    /// The t direction is periodic (closed ring): the last column of nodes is the first one.
    pub periodic: bool,
}

/// `n` + 1 points from `a` to `b` with geometric spacing: each interval is `ratio` times the previous one.
pub fn graded(a: f64, b: f64, n: usize, ratio: f64) -> Vec<f64> {
    let n = n.max(1);
    let mut w = Vec::with_capacity(n);
    let mut h = 1.0f64;
    for _ in 0..n {
        w.push(h);
        h *= ratio;
    }
    let tot: f64 = w.iter().sum();
    let mut out = Vec::with_capacity(n + 1);
    let mut x = a;
    out.push(a);
    for (i, wi) in w.iter().enumerate() {
        x += (b - a) * wi / tot;
        out.push(if i + 1 == n { b } else { x });
    }
    out
}

/// `n` + 1 equally spaced points from `a` to `b`.
pub fn uniform(a: f64, b: f64, n: usize) -> Vec<f64> {
    graded(a, b, n, 1.0)
}

fn signed_area(p: &[[f64; 2]]) -> f64 {
    let n = p.len();
    let mut s = 0.0f64;
    for i in 0..n {
        let j = (i + 1) % n;
        s += p[i][0] * p[j][1] - p[j][0] * p[i][1];
    }
    0.5 * s
}

impl Mesh2d {
    /// Structured mesh with corner grid lines `xs` × `ys` (ascending). Q8 mid-side nodes are placed at
    /// the edge midpoints.
    pub fn tensor(xs: &[f64], ys: &[f64], kind: ElemKind) -> Mesh2d {
        let nx = xs.len() - 1;
        let ny = ys.len() - 1;
        match kind {
            ElemKind::Q4 => {
                let id = |i: usize, j: usize| j * (nx + 1) + i;
                let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1));
                for &y in ys {
                    for &x in xs {
                        nodes.push([x, y]);
                    }
                }
                let mut elems = Vec::with_capacity(nx * ny);
                for j in 0..ny {
                    for i in 0..nx {
                        elems.push(vec![id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)]);
                    }
                }
                let ne = elems.len();
                Mesh2d { kind, nodes, elems, mat: vec![0; ne] }
            }
            ElemKind::Q8 => {
                // refined index grid (2nx+1) × (2ny+1), cell centres unused
                let mx = 2 * nx + 1;
                let mut idx = vec![usize::MAX; mx * (2 * ny + 1)];
                let mut nodes = Vec::new();
                for jj in 0..(2 * ny + 1) {
                    for ii in 0..mx {
                        if ii % 2 == 1 && jj % 2 == 1 {
                            continue;
                        }
                        let x = if ii % 2 == 0 { xs[ii / 2] } else { 0.5 * (xs[ii / 2] + xs[ii / 2 + 1]) };
                        let y = if jj % 2 == 0 { ys[jj / 2] } else { 0.5 * (ys[jj / 2] + ys[jj / 2 + 1]) };
                        idx[jj * mx + ii] = nodes.len();
                        nodes.push([x, y]);
                    }
                }
                let g = |ii: usize, jj: usize| idx[jj * mx + ii];
                let mut elems = Vec::with_capacity(nx * ny);
                for j in 0..ny {
                    for i in 0..nx {
                        let (a, b) = (2 * i, 2 * j);
                        elems.push(vec![
                            g(a, b),
                            g(a + 2, b),
                            g(a + 2, b + 2),
                            g(a, b + 2),
                            g(a + 1, b),
                            g(a + 2, b + 1),
                            g(a + 1, b + 2),
                            g(a, b + 1),
                        ]);
                    }
                }
                let ne = elems.len();
                Mesh2d { kind, nodes, elems, mat: vec![0; ne] }
            }
        }
    }

    /// O-grid between `inner(t)` and `outer(t)` for t in `ts` (ascending) and ρ in `rhos` (ascending,
    /// from 0 at the inner curve to 1 at the outer curve). Q8 mid-side nodes are placed at the
    /// parametric midpoints, so curved inner / outer boundaries are followed. Elements are
    /// oriented counter-clockwise whatever the direction of t.
    pub fn blended(
        inner: &dyn Fn(f64) -> [f64; 2],
        outer: &dyn Fn(f64) -> [f64; 2],
        ts: &[f64],
        rhos: &[f64],
        kind: ElemKind,
        opt: BlendOptions,
    ) -> Mesh2d {
        let nt = ts.len() - 1;
        let nr = rhos.len() - 1;
        let pos = |rho: f64, t: f64| -> [f64; 2] {
            let a = inner(t);
            let b = outer(t);
            [(1.0 - rho) * a[0] + rho * b[0], (1.0 - rho) * a[1] + rho * b[1]]
        };
        let mut nodes: Vec<[f64; 2]> = Vec::new();
        // keys: (2·i_rho, 2·j_t) on the doubled grid; mid-side keys have one odd index
        let mut map: HashMap<(usize, usize), usize> = HashMap::new();
        let tip_id = if opt.collapse_inner {
            nodes.push(inner(ts[0]));
            Some(0usize)
        } else {
            None
        };
        let ncol = 2 * nt;
        let mut get = |ii: usize, jj: usize, nodes: &mut Vec<[f64; 2]>| -> usize {
            let jj = if opt.periodic && jj == ncol { 0 } else { jj };
            if ii == 0
                && let Some(t) = tip_id
            {
                return t;
            }
            if let Some(&k) = map.get(&(ii, jj)) {
                return k;
            }
            let rho = if ii % 2 == 0 {
                rhos[ii / 2]
            } else if opt.collapse_inner && opt.quarter_point && ii == 1 && kind == ElemKind::Q8 {
                0.25 * rhos[1]
            } else {
                0.5 * (rhos[ii / 2] + rhos[ii / 2 + 1])
            };
            let t = if jj % 2 == 0 { ts[jj / 2] } else { 0.5 * (ts[jj / 2] + ts[jj / 2 + 1]) };
            let k = nodes.len();
            nodes.push(pos(rho, t));
            map.insert((ii, jj), k);
            k
        };
        let mut elems = Vec::with_capacity(nt * nr);
        for i in 0..nr {
            for j in 0..nt {
                let (a, b) = (2 * i, 2 * j);
                let c0 = get(a, b, &mut nodes);
                let c1 = get(a + 2, b, &mut nodes);
                let c2 = get(a + 2, b + 2, &mut nodes);
                let c3 = get(a, b + 2, &mut nodes);
                let mut e = vec![c0, c1, c2, c3];
                if kind == ElemKind::Q8 {
                    let m0 = get(a + 1, b, &mut nodes);
                    let m1 = get(a + 2, b + 1, &mut nodes);
                    let m2 = get(a + 1, b + 2, &mut nodes);
                    let m3 = get(a, b + 1, &mut nodes);
                    e.extend([m0, m1, m2, m3]);
                }
                elems.push(e);
            }
        }
        let ne = elems.len();
        let mut m = Mesh2d { kind, nodes, elems, mat: vec![0; ne] };
        m.orient_ccw();
        m
    }

    /// Reverses clockwise elements (signed area of the corner polygon, or of all nodes for
    /// collapsed elements, < 0).
    pub fn orient_ccw(&mut self) {
        for e in 0..self.elems.len() {
            let c: Vec<[f64; 2]> = self.elems[e].iter().map(|&n| self.nodes[n]).collect();
            let poly: Vec<[f64; 2]> = if self.kind == ElemKind::Q8 {
                vec![c[0], c[4], c[1], c[5], c[2], c[6], c[3], c[7]]
            } else {
                c[..4].to_vec()
            };
            if signed_area(&poly) < 0.0 {
                let el = &self.elems[e];
                // mirror local order: corners 0,3,2,1; mids 7,6,5,4
                let mut r = vec![el[0], el[3], el[2], el[1]];
                if self.kind == ElemKind::Q8 {
                    r.extend([el[7], el[6], el[5], el[4]]);
                }
                self.elems[e] = r;
            }
        }
    }

    pub fn n_nodes(&self) -> usize {
        self.nodes.len()
    }

    /// Node coordinates of element `e`.
    pub fn elem_coords(&self, e: usize) -> Vec<[f64; 2]> {
        self.elems[e].iter().map(|&n| self.nodes[n]).collect()
    }

    /// Appends another mesh of the same kind (node ids of `other` are shifted). Returns the offset.
    pub fn append(&mut self, other: &Mesh2d) -> usize {
        assert_eq!(self.kind, other.kind, "cannot append meshes of different element kinds");
        let off = self.nodes.len();
        self.nodes.extend_from_slice(&other.nodes);
        for (e, m) in other.elems.iter().zip(&other.mat) {
            self.elems.push(e.iter().map(|&n| n + off).collect());
            self.mat.push(*m);
        }
        off
    }

    /// Merges nodes closer than `tol` and renumbers. Returns old → new node index.
    pub fn merge_coincident(&mut self, tol: f64) -> Vec<usize> {
        let h = tol.max(1e-300);
        let key = |p: [f64; 2]| ((p[0] / h).round() as i64, (p[1] / h).round() as i64);
        let mut cells: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
        let mut map = vec![usize::MAX; self.nodes.len()];
        let mut new_nodes: Vec<[f64; 2]> = Vec::new();
        for (i, &p) in self.nodes.iter().enumerate() {
            let (kx, ky) = key(p);
            let mut found = None;
            'search: for dx in -1i64..=1 {
                for dy in -1i64..=1 {
                    if let Some(list) = cells.get(&(kx + dx, ky + dy)) {
                        for &q in list {
                            let pq = new_nodes[q];
                            if (pq[0] - p[0]).hypot(pq[1] - p[1]) <= tol {
                                found = Some(q);
                                break 'search;
                            }
                        }
                    }
                }
            }
            map[i] = match found {
                Some(q) => q,
                None => {
                    let q = new_nodes.len();
                    new_nodes.push(p);
                    cells.entry((kx, ky)).or_default().push(q);
                    q
                }
            };
        }
        self.nodes = new_nodes;
        for e in self.elems.iter_mut() {
            for n in e.iter_mut() {
                *n = map[*n];
            }
        }
        map
    }

    /// Mesh rotated by `angle` (rad) about the origin.
    pub fn rotated(&self, angle: f64) -> Mesh2d {
        let (s, c) = angle.sin_cos();
        let mut m = self.clone();
        for p in m.nodes.iter_mut() {
            *p = [c * p[0] - s * p[1], s * p[0] + c * p[1]];
        }
        m
    }

    /// Nodes satisfying a predicate on their coordinates.
    pub fn nodes_where(&self, pred: impl Fn([f64; 2]) -> bool) -> Vec<usize> {
        (0..self.nodes.len()).filter(|&i| pred(self.nodes[i])).collect()
    }

    /// Nodes used by at least one element.
    pub fn used_nodes(&self) -> Vec<bool> {
        let mut u = vec![false; self.nodes.len()];
        for e in &self.elems {
            for &n in e {
                u[n] = true;
            }
        }
        u
    }

    /// Local node indices of edge `local` ([a, b] or [a, b, mid]).
    pub fn local_edge(kind: ElemKind, local: usize) -> Vec<usize> {
        let a = local;
        let b = (local + 1) % 4;
        match kind {
            ElemKind::Q4 => vec![a, b],
            ElemKind::Q8 => vec![a, b, 4 + local],
        }
    }

    /// Edges that belong to exactly one element (degenerate edges of collapsed elements excluded).
    pub fn boundary_edges(&self) -> Vec<Edge> {
        let mut count: HashMap<(usize, usize), usize> = HashMap::new();
        for e in &self.elems {
            for l in 0..4 {
                let (a, b) = (e[l], e[(l + 1) % 4]);
                if a != b {
                    *count.entry((a.min(b), a.max(b))).or_insert(0) += 1;
                }
            }
        }
        let mut out = Vec::new();
        for (ei, e) in self.elems.iter().enumerate() {
            for l in 0..4 {
                let (a, b) = (e[l], e[(l + 1) % 4]);
                if a != b && count[&(a.min(b), a.max(b))] == 1 {
                    let nodes = Self::local_edge(self.kind, l).iter().map(|&k| e[k]).collect();
                    out.push(Edge { elem: ei, local: l, nodes });
                }
            }
        }
        out
    }

    /// Boundary edges all of whose nodes satisfy `pred`.
    pub fn edges_where(&self, pred: impl Fn([f64; 2]) -> bool) -> Vec<Edge> {
        self.boundary_edges().into_iter().filter(|ed| ed.nodes.iter().all(|&n| pred(self.nodes[n]))).collect()
    }

    /// Ordered chain of the corner nodes of a connected set of edges (open curve), starting at the
    /// end that comes first in the edges' own direction. Mid-side nodes are not included.
    pub fn edge_chain(&self, edges: &[Edge]) -> Result<Vec<usize>, String> {
        if edges.is_empty() {
            return Ok(vec![]);
        }
        let mut next: HashMap<usize, usize> = HashMap::new();
        let mut has_prev: HashMap<usize, bool> = HashMap::new();
        for ed in edges {
            let (a, b) = (ed.nodes[0], ed.nodes[1]);
            if next.insert(a, b).is_some() {
                return Err("edges do not form a simple chain".into());
            }
            has_prev.insert(b, true);
        }
        let starts: Vec<usize> = next.keys().copied().filter(|a| !has_prev.contains_key(a)).collect();
        if starts.len() != 1 {
            return Err(format!("edges form {} open chains (need exactly one)", starts.len()));
        }
        let mut chain = vec![starts[0]];
        let mut cur = starts[0];
        while let Some(&n) = next.get(&cur) {
            chain.push(n);
            cur = n;
            if chain.len() > edges.len() + 1 {
                return Err("edge chain is cyclic".into());
            }
        }
        Ok(chain)
    }
}

/// Point of a polyline at arc-length fraction `t` ∈ [0, 1].
pub fn polyline_point(pts: &[[f64; 2]], t: f64) -> [f64; 2] {
    let lens: Vec<f64> = pts.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).collect();
    let tot: f64 = lens.iter().sum();
    let mut s = t.clamp(0.0, 1.0) * tot;
    for (i, &l) in lens.iter().enumerate() {
        if s <= l || i + 1 == lens.len() {
            let f = if l > 0.0 { (s / l).clamp(0.0, 1.0) } else { 0.0 };
            return [pts[i][0] + f * (pts[i + 1][0] - pts[i][0]), pts[i][1] + f * (pts[i + 1][1] - pts[i][1])];
        }
        s -= l;
    }
    pts[pts.len() - 1]
}

/// Arc-length fractions of the vertices of a polyline.
pub fn polyline_params(pts: &[[f64; 2]]) -> Vec<f64> {
    let mut acc = vec![0.0f64];
    for w in pts.windows(2) {
        let l = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
        let last = *acc.last().unwrap_or(&0.0);
        acc.push(last + l);
    }
    let tot = acc.last().copied().unwrap_or(1.0).max(1e-300);
    acc.iter().map(|a| a / tot).collect()
}

/// Spider (rosette) mesh around a point `tip` out to the polyline `boundary`, which must be visible
/// from `tip` (star-shaped region) and run counter-clockwise around it. Rays are distributed over each
/// polyline segment uniformly in angle seen from the tip (`rays[s]` intervals on segment s), so
/// polyline vertices are always nodes. `rhos`: ring fractions 0 = tip … 1 = boundary.
pub fn spider_mesh(
    tip: [f64; 2],
    boundary: &[[f64; 2]],
    rays: &[usize],
    rhos: &[f64],
    kind: ElemKind,
    quarter_point: bool,
) -> Result<Mesh2d, String> {
    if boundary.len() < 2 || rays.len() != boundary.len() - 1 {
        return Err("spider_mesh: need one ray count per boundary segment".into());
    }
    let params = polyline_params(boundary);
    let mut ts: Vec<f64> = vec![0.0];
    let ang = |p: [f64; 2]| (p[1] - tip[1]).atan2(p[0] - tip[0]);
    for s in 0..boundary.len() - 1 {
        let (a, b) = (boundary[s], boundary[s + 1]);
        let th_a = ang(a);
        let mut th_b = ang(b);
        while th_b < th_a - 1e-12 {
            th_b += 2.0 * std::f64::consts::PI;
        }
        let seg_len = (b[0] - a[0]).hypot(b[1] - a[1]);
        let n = rays[s].max(1);
        for k in 1..=n {
            if k == n {
                ts.push(params[s + 1]);
                continue;
            }
            let th = th_a + (th_b - th_a) * k as f64 / n as f64;
            // intersect ray tip + r (cos th, sin th) with segment a + f (b − a)
            let (dx, dy) = (th.cos(), th.sin());
            let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
            let det = dx * (-ey) - dy * (-ex);
            if det.abs() < 1e-300 {
                return Err("spider_mesh: ray parallel to a boundary segment".into());
            }
            let (rx, ry) = (a[0] - tip[0], a[1] - tip[1]);
            let f = (dx * ry - dy * rx) / det;
            let f = f.clamp(0.0, 1.0);
            ts.push(params[s] + f * (params[s + 1] - params[s]) * if seg_len > 0.0 { 1.0 } else { 0.0 });
        }
    }
    let inner = move |_t: f64| tip;
    let bnd = boundary.to_vec();
    let outer = move |t: f64| polyline_point(&bnd, t);
    Ok(Mesh2d::blended(
        &inner,
        &outer,
        &ts,
        rhos,
        kind,
        BlendOptions { collapse_inner: true, quarter_point, periodic: false },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_q8_counts() {
        let m = Mesh2d::tensor(&uniform(0.0, 1.0, 3), &uniform(0.0, 1.0, 2), ElemKind::Q8);
        assert_eq!(m.elems.len(), 6);
        assert_eq!(m.nodes.len(), 7 * 5 - 6);
        assert_eq!(m.boundary_edges().len(), 10);
    }
}
