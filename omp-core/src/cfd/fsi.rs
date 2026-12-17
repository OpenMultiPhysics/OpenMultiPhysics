//! Fluid–structure interaction of CFD bodies with flexible (finite element) structures, and the immersed boundary
//! markers of the detailed (element-wise) coupling.
//!
//! * [`Markers`]: Lagrangian points on a structure surface for the immersed boundary method of the `omp-lbm` helper
//!   (`IBM` command). A marker is tied to a rigid object (object-local point), to a surface triangle of an FE part
//!   (corner nodes and barycentric weights) or to the section of a line element (end nodes, position along it and
//!   an offset in the section). Every marker stands for an area of the surface (2D lattices: a length); its force
//!   goes to the nodes with the same weights that place it, so the nodal loads are consistent with the element
//!   interpolation.
//! * [`Flex`]: the nodes of an FE connection area wired to a CFD body: their states, a weighted best-fit rigid
//!   motion (Horn's quaternion method; the reference motion of the markers between two exchanges and the pose of the
//!   voxelized shape of the simplified coupling), the distribution of a resultant force and torque over the nodes and
//!   closed surfaces of the part for the voxelizer.

use super::geom::{Tri, V3, add, cross, dot, norm, qconj, qmul, qrot, scale, sub, unit};
use crate::assemble::NodeSet;
use std::collections::HashMap;
use std::f64::consts::PI;

/// How a marker follows the structure.
#[derive(Clone, Copy, Debug)]
pub enum Anchor {
    /// fixed point of a rigid object (object-local coordinates [m])
    Rigid(V3),
    /// point of a surface triangle: corner nodes (indices into the node list of the [`Flex`]) and barycentric weights
    Tri([u32; 3], [f64; 3]),
    /// point of a line element's section: end nodes (indices), fraction along the element, offset in the section
    /// (along its y and z directions) [m]
    Seg([u32; 2], f64, [f64; 2]),
}

/// Immersed boundary markers of an object.
#[derive(Clone, Debug, Default)]
pub struct Markers {
    /// the markers lie on a mid-surface wetted on both sides (shells): pressure probes on both sides, no wall model
    pub two_sided: bool,
    pub at: Vec<Anchor>,
    /// area the marker stands for [m²] (2D lattice: length [m])
    pub area: Vec<f64>,
    /// outward normal (shells: the side of the element normal) in the reference configuration (rigid objects: object
    /// frame), for the surface pressure
    pub normal: Vec<V3>,
}

impl Markers {
    pub fn len(&self) -> usize {
        self.at.len()
    }
    pub fn is_empty(&self) -> bool {
        self.at.is_empty()
    }
    /// Maximum cross-section offset `|[off_y, off_z]|` among `Anchor::Seg` markers (0 if none are offset).
    pub fn max_seg_offset(&self) -> f64 {
        self.at.iter().fold(0.0_f64, |m, a| match *a {
            Anchor::Seg(_, _, off) => m.max(off[0].hypot(off[1])),
            _ => m,
        })
    }
    /// Retains only markers for which `keep(anchor)` returns `true`.
    pub fn retain<F: FnMut(Anchor) -> bool>(&mut self, mut keep: F) {
        let mut w = 0usize;
        for r in 0..self.at.len() {
            if keep(self.at[r]) {
                if w != r {
                    self.at[w] = self.at[r];
                    self.area[w] = self.area[r];
                    self.normal[w] = self.normal[r];
                }
                w += 1;
            }
        }
        self.at.truncate(w);
        self.area.truncate(w);
        self.normal.truncate(w);
    }
    fn push(&mut self, a: Anchor, area: f64, n: V3) {
        self.at.push(a);
        self.area.push(area);
        self.normal.push(n);
    }
}

/// Subdivides the triangle (p0, p1, p2) into m² equal sub-triangles of edge ≤ h and calls `f` with the barycentric
/// weights of their centroids and their area.
fn tri_samples(p: [V3; 3], h: f64, mut f: impl FnMut([f64; 3], f64)) {
    let e = [norm(sub(p[1], p[0])), norm(sub(p[2], p[1])), norm(sub(p[0], p[2]))];
    let area = 0.5 * norm(cross(sub(p[1], p[0]), sub(p[2], p[0])));
    if area <= 0.0 {
        return;
    }
    let m = ((e[0].max(e[1]).max(e[2]) / h.max(1e-12)).ceil() as usize).clamp(1, 400);
    let mf = m as f64;
    let a = area / (mf * mf);
    for i in 0..m {
        for j in 0..m - i {
            // upward sub-triangle (i, j), (i+1, j), (i, j+1); downward one (i+1, j), (i, j+1), (i+1, j+1)
            let (u, v) = ((i as f64 + 1.0 / 3.0) / mf, (j as f64 + 1.0 / 3.0) / mf);
            f([1.0 - u - v, u, v], a);
            if i + j + 2 <= m {
                let (u, v) = ((i as f64 + 2.0 / 3.0) / mf, (j as f64 + 2.0 / 3.0) / mf);
                f([1.0 - u - v, u, v], a);
            }
        }
    }
}

fn bary(p: [V3; 3], w: [f64; 3]) -> V3 {
    add(add(scale(p[0], w[0]), scale(p[1], w[1])), scale(p[2], w[2]))
}

/// Markers on the triangles of a rigid object's closed mesh (object-local) with spacing ≤ h [m].
pub fn rigid_mesh(mesh: &[Tri], h: f64) -> Markers {
    let mut m = Markers::default();
    // outward normals whatever the winding of the mesh (STL files may be inward)
    let vs: f64 = mesh.iter().map(|t| dot(t[0], cross(t[1], t[2]))).sum();
    let sg = if vs < 0.0 { -1.0 } else { 1.0 };
    for t in mesh {
        let n = scale(unit(cross(sub(t[1], t[0]), sub(t[2], t[0]))), sg);
        tri_samples(*t, h, |w, a| m.push(Anchor::Rigid(bary(*t, w)), a, n));
    }
    m
}

/// Markers on the closed outline of a rigid object in a 2D lattice (object-local x–y) with spacing ≤ h [m]; the area
/// of a marker is its length.
pub fn rigid_poly(poly: &[[f64; 2]], h: f64) -> Markers {
    let mut m = Markers::default();
    let n = poly.len();
    // orientation: outward normals of a counter-clockwise polygon point to the right of the edges
    let sa: f64 = (0..n).map(|i| poly[i][0] * poly[(i + 1) % n][1] - poly[(i + 1) % n][0] * poly[i][1]).sum();
    let sgn = if sa >= 0.0 { 1.0 } else { -1.0 };
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        let d = [b[0] - a[0], b[1] - a[1]];
        let l = d[0].hypot(d[1]);
        if l <= 0.0 {
            continue;
        }
        let k = ((l / h.max(1e-12)).ceil() as usize).clamp(1, 100_000);
        let nrm = [sgn * d[1] / l, -sgn * d[0] / l, 0.0];
        for j in 0..k {
            let s = (j as f64 + 0.5) / k as f64;
            m.push(Anchor::Rigid([a[0] + s * d[0], a[1] + s * d[1], 0.0]), l / k as f64, nrm);
        }
    }
    m
}

/// Corner nodes of a facet / element given by its node list (Chrono order: corners first): a triangle (3, 6 nodes)
/// or a quadrilateral (4, 8, 9 nodes), as one or two triangles.
fn facet_tris(nodes: &[i32]) -> Vec<[i32; 3]> {
    match nodes.len() {
        3 | 6 | 7 => vec![[nodes[0], nodes[1], nodes[2]]],
        n if n >= 4 => vec![[nodes[0], nodes[1], nodes[2]], [nodes[0], nodes[2], nodes[3]]],
        _ => vec![],
    }
}

/// What the wired connection area is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FlexKind {
    /// boundary faces of a solid part
    Solid,
    /// shell elements (a mid-surface, wetted on both sides)
    Shell,
    /// line elements (beams, cables) with their section
    Line,
}

/// The nodes of an FE connection area coupled to a CFD body.
pub struct Flex {
    pub kind: FlexKind,
    pub label: String,
    /// global FEA node ids
    pub nodes: Vec<i32>,
    /// reference positions (t = 0) and weights (the surface area / length share of every node)
    pub ref_pos: Vec<V3>,
    pub weight: Vec<f64>,
    pub ref_c: V3,
    /// surface triangles (indices into `nodes`) with the reference normal × area, or line segments
    pub tris: Vec<([u32; 3], V3)>,
    pub segs: Vec<[u32; 2]>,
    /// section of the line elements: circular, width y (diameter), width z, section y direction
    pub section: (bool, f64, f64, V3),
    /// the nodes have rotations (beams, Reissner shells): reference and current orientation, angular velocity
    pub rot: bool,
    pub ref_q: Vec<[f64; 4]>,
    pub qn: Vec<[f64; 4]>,
    pub wn: Vec<V3>,
    // state of the last update (absolute frame)
    pub pos: Vec<V3>,
    pub vel: Vec<V3>,
    /// best-fit rigid motion: centroid, rotation from the reference, centroid velocity, angular velocity
    pub c: V3,
    pub q: [f64; 4],
    pub v: V3,
    pub w: V3,
    /// nodal loads applied in the last exchange [N], nodal torques [N·m] (rotational nodes)
    pub f_nodes: Vec<V3>,
    pub t_nodes: Vec<V3>,
}

impl Flex {
    /// The FE nodes of a connection area (`set`) at the current state (`states`: positions and velocities of
    /// `set.nodes`).
    pub fn new(set: &NodeSet, states: &[[f64; 13]]) -> Result<Flex, String> {
        if set.mp.is_some() {
            return Err(format!(
                "{}: CFD fluid loads need an FE part with 'Elastic (corotational / ANCF)' physics (not a multiphysics part)",
                set.label
            ));
        }
        let kind = match set.part_dim {
            1 => FlexKind::Line,
            2 => FlexKind::Shell,
            _ => FlexKind::Solid,
        };
        let index: HashMap<i32, u32> = set.nodes.iter().enumerate().map(|(i, n)| (*n, i as u32)).collect();
        let ref_pos: Vec<V3> = states.iter().map(|s| [s[0], s[1], s[2]]).collect();
        let mut weight = vec![0.0; set.nodes.len()];
        let mut tris = vec![];
        let mut segs = vec![];
        match kind {
            FlexKind::Line => {
                for s in &set.segs {
                    let (Some(&a), Some(&b)) = (index.get(&s[0]), index.get(&s[1])) else { continue };
                    let l = norm(sub(ref_pos[b as usize], ref_pos[a as usize]));
                    weight[a as usize] += 0.5 * l;
                    weight[b as usize] += 0.5 * l;
                    segs.push([a, b]);
                }
                if segs.is_empty() {
                    return Err(format!(
                        "{}: the connection area contains no complete line elements (select all nodes of the elements that are in the flow)",
                        set.label
                    ));
                }
            }
            _ => {
                for (fnodes, av) in &set.facets {
                    let nrm = unit(*av);
                    for t in facet_tris(fnodes) {
                        let (Some(&a), Some(&b), Some(&c)) = (index.get(&t[0]), index.get(&t[1]), index.get(&t[2]))
                        else {
                            continue;
                        };
                        let (pa, pb, pc) = (ref_pos[a as usize], ref_pos[b as usize], ref_pos[c as usize]);
                        let ar = 0.5 * norm(cross(sub(pb, pa), sub(pc, pa)));
                        for k in [a, b, c] {
                            weight[k as usize] += ar / 3.0;
                        }
                        tris.push(([a, b, c], scale(nrm, ar)));
                    }
                }
                if tris.is_empty() {
                    return Err(format!(
                        "{}: the connection area contains no surface faces (solids: boundary faces, shells: elements whose nodes are all in the area); select the whole wetted surface",
                        set.label
                    ));
                }
            }
        }
        let section = set.section.map(|(c, wy, wz, y)| (c, wy, wz, y)).unwrap_or((true, 0.0, 0.0, [0.0, 1.0, 0.0]));
        let wsum: f64 = weight.iter().sum();
        if wsum <= 0.0 {
            weight.iter_mut().for_each(|w| *w = 1.0);
        }
        let n = set.nodes.len();
        let ref_q: Vec<[f64; 4]> = states.iter().map(|s| [s[6], s[7], s[8], s[9]]).collect();
        let mut f = Flex {
            kind,
            label: set.label.clone(),
            rot: set.rot,
            qn: ref_q.clone(),
            ref_q,
            wn: vec![[0.0; 3]; n],
            nodes: set.nodes.clone(),
            ref_pos: ref_pos.clone(),
            weight,
            ref_c: [0.0; 3],
            tris,
            segs,
            section,
            pos: ref_pos,
            vel: vec![[0.0; 3]; n],
            c: [0.0; 3],
            q: [1.0, 0.0, 0.0, 0.0],
            v: [0.0; 3],
            w: [0.0; 3],
            f_nodes: vec![[0.0; 3]; n],
            t_nodes: vec![[0.0; 3]; n],
        };
        f.ref_c = f.centroid(&f.ref_pos);
        f.update(states);
        Ok(f)
    }

    fn centroid(&self, p: &[V3]) -> V3 {
        let ws: f64 = self.weight.iter().sum();
        let mut c = [0.0; 3];
        for (x, w) in p.iter().zip(&self.weight) {
            c = add(c, scale(*x, *w));
        }
        scale(c, 1.0 / ws.max(1e-300))
    }

    /// Weighted inertia-like tensor J = Σ w (|r|² I − r rᵀ) of the current positions about `c`.
    fn j_tensor(&self, c: V3) -> [[f64; 3]; 3] {
        let mut j = [[0.0; 3]; 3];
        for (x, w) in self.pos.iter().zip(&self.weight) {
            let r = sub(*x, c);
            let r2 = dot(r, r);
            for a in 0..3 {
                for b in 0..3 {
                    j[a][b] += w * ((if a == b { r2 } else { 0.0 }) - r[a] * r[b]);
                }
            }
        }
        j
    }

    /// New node states (positions, velocities) and the best-fit rigid motion.
    pub fn update(&mut self, states: &[[f64; 13]]) {
        for (k, s) in states.iter().enumerate().take(self.nodes.len()) {
            self.pos[k] = [s[0], s[1], s[2]];
            self.vel[k] = [s[3], s[4], s[5]];
            self.qn[k] = [s[6], s[7], s[8], s[9]];
            self.wn[k] = [s[10], s[11], s[12]];
        }
        let c = self.centroid(&self.pos);
        let v = self.centroid(&self.vel);
        // Horn: S = Σ w (x_ref − c_ref)(x − c)ᵀ, q = eigenvector of the largest eigenvalue of N(S)
        let mut sm = [[0.0; 3]; 3];
        for k in 0..self.nodes.len() {
            let a = sub(self.ref_pos[k], self.ref_c);
            let b = sub(self.pos[k], c);
            for i in 0..3 {
                for j in 0..3 {
                    sm[i][j] += self.weight[k] * a[i] * b[j];
                }
            }
        }
        let [[sxx, sxy, sxz], [syx, syy, syz], [szx, szy, szz]] = sm;
        let n = [
            [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
            [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
            [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
            [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
        ];
        let mut q = max_eigvec4(n, self.q);
        if dot4(q, self.q) < 0.0 {
            q = q.map(|x| -x);
        }
        // angular velocity: J ω = Σ w r × (v_k − v)
        let mut l = [0.0; 3];
        for k in 0..self.nodes.len() {
            l = add(l, scale(cross(sub(self.pos[k], c), sub(self.vel[k], v)), self.weight[k]));
        }
        let j = self.j_tensor(c);
        self.c = c;
        self.q = q;
        self.v = v;
        self.w = solve3_reg(j, l);
    }

    /// Position and velocity of a marker at the current state.
    pub fn marker_state(&self, a: &Anchor) -> (V3, V3) {
        match *a {
            Anchor::Tri(n, w) => {
                let p = |k: usize| self.pos[n[k] as usize];
                let v = |k: usize| self.vel[n[k] as usize];
                (bary([p(0), p(1), p(2)], w), bary([v(0), v(1), v(2)], w))
            }
            Anchor::Seg(n, s, off) => {
                let (pa, pb) = (self.pos[n[0] as usize], self.pos[n[1] as usize]);
                let (va, vb) = (self.vel[n[0] as usize], self.vel[n[1] as usize]);
                let x = add(scale(pa, 1.0 - s), scale(pb, s));
                let v = add(scale(va, 1.0 - s), scale(vb, s));
                if off == [0.0; 2] {
                    return (x, v);
                }
                let r = self.section_offset(n, s, off);
                let w = if self.rot {
                    add(scale(self.wn[n[0] as usize], 1.0 - s), scale(self.wn[n[1] as usize], s))
                } else {
                    [0.0; 3]
                };
                (add(x, r), add(v, cross(w, r)))
            }
            Anchor::Rigid(p) => (
                add(self.c, qrot(self.q, sub(p, self.ref_c))),
                add(self.v, cross(self.w, qrot(self.q, sub(p, self.ref_c)))),
            ),
        }
    }

    /// Blended incremental rotation quaternion from the reference configuration for line element `n` at fraction `s`.
    fn seg_rot(&self, n: [u32; 2], s: f64) -> [f64; 4] {
        let (a, b) = (n[0] as usize, n[1] as usize);
        let ra = qmul(self.qn[a], qconj(self.ref_q[a]));
        let mut rb = qmul(self.qn[b], qconj(self.ref_q[b]));
        if ra[0] * rb[0] + ra[1] * rb[1] + ra[2] * rb[2] + ra[3] * rb[3] < 0.0 {
            rb = rb.map(|x| -x);
        }
        let q: [f64; 4] = std::array::from_fn(|k| ra[k] * (1.0 - s) + rb[k] * s);
        let l = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt().max(1e-300);
        q.map(|x| x / l)
    }

    /// Offset of a section point (`off` along the section's y, z) of the line element `n` at fraction `s`, absolute
    /// frame: with rotational nodes the reference section turns with the nodes (twist, bending), else the section is
    /// set up from the current axis and the section y direction.
    fn section_offset(&self, n: [u32; 2], s: f64, off: [f64; 2]) -> V3 {
        let (a, b) = (n[0] as usize, n[1] as usize);
        if self.rot {
            let (ey, ez) = self.section_axes(self.ref_pos[a], self.ref_pos[b]);
            let r0 = add(scale(ey, off[0]), scale(ez, off[1]));
            return qrot(self.seg_rot(n, s), r0);
        }
        let (ey, ez) = self.section_axes(self.pos[a], self.pos[b]);
        add(scale(ey, off[0]), scale(ez, off[1]))
    }

    /// Nodal torques [N·m] (absolute frame) of the marker forces `f` that act off the axis of line elements (section
    /// markers): the moment of each force about the axis point, split like the force. Zero without rotational nodes.
    pub fn gather_torque(&self, m: &Markers, f: &[V3]) -> Vec<V3> {
        let mut out = vec![[0.0; 3]; self.nodes.len()];
        if !self.rot {
            return out;
        }
        for (a, fk) in m.at.iter().zip(f) {
            if let Anchor::Seg(n, s, off) = *a
                && off != [0.0; 2]
            {
                let t = cross(self.section_offset(n, s, off), *fk);
                out[n[0] as usize] = add(out[n[0] as usize], scale(t, 1.0 - s));
                out[n[1] as usize] = add(out[n[1] as usize], scale(t, s));
            }
        }
        out
    }

    /// Section axes (y, z) of a line element from a to b.
    fn section_axes(&self, a: V3, b: V3) -> (V3, V3) {
        let t = unit(sub(b, a));
        let mut y = sub(self.section.3, scale(t, dot(self.section.3, t)));
        if norm(y) < 1e-9 {
            let h = if t[0].abs() < 0.9 { [1.0, 0.0, 0.0] } else { [0.0, 1.0, 0.0] };
            y = cross(t, h);
        }
        let y = unit(y);
        (y, cross(t, y))
    }

    /// Markers of the coupled surface with spacing ≤ h [m]. `dim3`: 3D lattice; else 2D: markers on the element axes
    /// of line parts, or on the cross-section of shells and solids with the plane z = `z0`, area = length; `dx`: cell
    /// size.
    pub fn markers(&self, h: f64, dim3: bool, dx: f64, z0: f64) -> Markers {
        let mut m = Markers { two_sided: self.kind == FlexKind::Shell, ..Default::default() };
        if !dim3 && self.kind != FlexKind::Line {
            for (t, a, b) in self.slice(z0) {
                let pa =
                    bary([self.ref_pos[t[0] as usize], self.ref_pos[t[1] as usize], self.ref_pos[t[2] as usize]], a);
                let pb =
                    bary([self.ref_pos[t[0] as usize], self.ref_pos[t[1] as usize], self.ref_pos[t[2] as usize]], b);
                let l = norm(sub(pb, pa));
                let nr = self.tris.iter().find(|x| x.0 == t).map(|x| x.1).unwrap_or([0.0; 3]);
                let n2 = unit([nr[0], nr[1], 0.0]);
                let k = ((l / h.max(1e-12)).ceil() as usize).clamp(1, 100_000);
                for i in 0..k {
                    let s = (i as f64 + 0.5) / k as f64;
                    let w: [f64; 3] = std::array::from_fn(|j| a[j] * (1.0 - s) + b[j] * s);
                    m.push(Anchor::Tri(t, w), l / k as f64, n2);
                }
            }
            return m;
        }
        match self.kind {
            FlexKind::Line => {
                let (circ, wy, wz, _) = self.section;
                let mut deg = if !dim3 { vec![0usize; self.nodes.len()] } else { Vec::new() };
                if !dim3 {
                    for s in &self.segs {
                        deg[s[0] as usize] += 1;
                        deg[s[1] as usize] += 1;
                    }
                }
                for s in &self.segs {
                    let (pa, pb) = (self.ref_pos[s[0] as usize], self.ref_pos[s[1] as usize]);
                    let l = norm(sub(pb, pa));
                    if l <= 0.0 {
                        continue;
                    }
                    let ns = ((l / h.max(1e-12)).ceil() as usize).clamp(1, 100_000);
                    let ds = l / ns as f64;
                    let (ey, ez) = self.section_axes(pa, pb);
                    let perim = if circ { PI * wy } else { 2.0 * (wy + wz) };
                    // In-plane transverse axis for 2D lattices: use `ey` (width `wy`) when `ey` lies
                    // in the x–y plane, or `ez` (width `wz`, or `wy` if circular) when `ydir` is along z.
                    let (in_y, thick_2d, n_2d) = if !dim3 && ey[2].abs() > 0.7 && ez[2].abs() < 0.7 {
                        let w_in = if circ { wy } else { wz };
                        (false, w_in, unit([ez[0], ez[1], 0.0]))
                    } else {
                        (true, wy, unit([ey[0], ey[1], 0.0]))
                    };
                    let resolved_2d = !dim3 && thick_2d >= 1.5 * h && norm(n_2d) > 0.5;
                    for i in 0..ns {
                        let f = (i as f64 + 0.5) / ns as f64;
                        if !dim3 {
                            if resolved_2d {
                                let half_w = 0.5 * thick_2d;
                                let (off_p, off_m) = if in_y {
                                    ([half_w, 0.0], [-half_w, 0.0])
                                } else {
                                    ([0.0, half_w], [0.0, -half_w])
                                };
                                m.push(Anchor::Seg(*s, f, off_p), ds, n_2d);
                                m.push(Anchor::Seg(*s, f, off_m), ds, scale(n_2d, -1.0));
                            } else {
                                m.push(Anchor::Seg(*s, f, [0.0; 2]), ds, [0.0; 3]);
                            }
                        } else if perim < 3.0 * h {
                            // a section thinner than the marker spacing: a line of markers, each a strip one cell wide
                            m.push(Anchor::Seg(*s, f, [0.0; 2]), ds * dx, [0.0; 3]);
                        } else if circ {
                            let nr = ((perim / h).ceil() as usize).max(6);
                            for k in 0..nr {
                                let th = 2.0 * PI * (k as f64 + 0.5) / nr as f64;
                                let off = [0.5 * wy * th.cos(), 0.5 * wy * th.sin()];
                                m.push(
                                    Anchor::Seg(*s, f, off),
                                    ds * perim / nr as f64,
                                    add(scale(ey, th.cos()), scale(ez, th.sin())),
                                );
                            }
                        } else {
                            // the four sides of the rectangle
                            for (len, c0, d, nrm) in [
                                (wz, [0.5 * wy, -0.5 * wz], [0.0, 1.0], ey),
                                (wz, [-0.5 * wy, 0.5 * wz], [0.0, -1.0], scale(ey, -1.0)),
                                (wy, [0.5 * wy, 0.5 * wz], [-1.0, 0.0], ez),
                                (wy, [-0.5 * wy, -0.5 * wz], [1.0, 0.0], scale(ez, -1.0)),
                            ] {
                                let k = ((len / h).ceil() as usize).max(1);
                                for j in 0..k {
                                    let u = (j as f64 + 0.5) / k as f64 * len;
                                    m.push(
                                        Anchor::Seg(*s, f, [c0[0] + d[0] * u, c0[1] + d[1] * u]),
                                        ds * len / k as f64,
                                        nrm,
                                    );
                                }
                            }
                        }
                    }
                    // Close the 2D beam perimeter with end-cap markers on exposed (degree-1) ends so
                    // wake base pressure acts across the section and enclosed-fluid winding is closed.
                    if resolved_2d {
                        let t_ax = unit([pb[0] - pa[0], pb[1] - pa[1], 0.0]);
                        let nc = ((thick_2d / h.max(1e-12)).ceil() as usize).clamp(1, 100_000);
                        let dc = thick_2d / nc as f64;
                        for (end_idx, frac, n_cap) in [
                            (s[0] as usize, 0.0, scale(t_ax, -1.0)),
                            (s[1] as usize, 1.0, t_ax),
                        ] {
                            if deg[end_idx] == 1 {
                                for j in 0..nc {
                                    let u = ((j as f64 + 0.5) / nc as f64 - 0.5) * thick_2d;
                                    let off = if in_y { [u, 0.0] } else { [0.0, u] };
                                    m.push(Anchor::Seg(*s, frac, off), dc, n_cap);
                                }
                            }
                        }
                    }
                }
            }
            _ => {
                for (t, av) in &self.tris {
                    let p = [self.ref_pos[t[0] as usize], self.ref_pos[t[1] as usize], self.ref_pos[t[2] as usize]];
                    let n = unit(*av);
                    tri_samples(p, h, |w, a| m.push(Anchor::Tri(*t, w), a, n));
                }
            }
        }
        m
    }

    /// Adds the forces `f` [N] of the markers `m` to the nodes they belong to.
    pub fn gather(&self, m: &Markers, f: &[V3]) -> Vec<V3> {
        let mut out = vec![[0.0; 3]; self.nodes.len()];
        for (a, fk) in m.at.iter().zip(f) {
            match *a {
                Anchor::Tri(n, w) => {
                    for k in 0..3 {
                        out[n[k] as usize] = add(out[n[k] as usize], scale(*fk, w[k]));
                    }
                }
                Anchor::Seg(n, s, _) => {
                    out[n[0] as usize] = add(out[n[0] as usize], scale(*fk, 1.0 - s));
                    out[n[1] as usize] = add(out[n[1] as usize], scale(*fk, s));
                }
                Anchor::Rigid(_) => {}
            }
        }
        out
    }

    /// Current unit normal of a marker (zero for markers without one): the deformed element's normal on the side of
    /// the reference normal `n0`, the turned section direction of beam section markers.
    pub fn marker_normal(&self, a: &Anchor, n0: V3, dim3: bool) -> V3 {
        if norm(n0) == 0.0 {
            return [0.0; 3];
        }
        let n = match *a {
            Anchor::Tri(t, _) => {
                let p = |k: usize| self.pos[t[k] as usize];
                let nc = unit(cross(sub(p(1), p(0)), sub(p(2), p(0))));
                let nr = qrot(self.q, n0);
                let nc = if dot(nc, nr) < 0.0 { scale(nc, -1.0) } else { nc };
                if dim3 { nc } else { [nc[0], nc[1], 0.0] }
            }
            Anchor::Seg(seg, s, _) => {
                let nr = if self.rot {
                    qrot(self.seg_rot(seg, s), n0)
                } else {
                    let (ia, ib) = (seg[0] as usize, seg[1] as usize);
                    let t0 = unit(sub(self.ref_pos[ib], self.ref_pos[ia]));
                    let (ey0, ez0) = self.section_axes(self.ref_pos[ia], self.ref_pos[ib]);
                    let t1 = unit(sub(self.pos[ib], self.pos[ia]));
                    let (ey1, ez1) = self.section_axes(self.pos[ia], self.pos[ib]);
                    add(add(scale(t1, dot(n0, t0)), scale(ey1, dot(n0, ey0))), scale(ez1, dot(n0, ez0)))
                };
                if dim3 { nr } else { [nr[0], nr[1], 0.0] }
            }
            _ => qrot(self.q, n0),
        };
        if norm(n) > 1e-12 { unit(n) } else { [0.0; 3] }
    }

    /// Surface pressure of every node [Pa]: the area-weighted mean of the marker pressures `p` over the markers of the
    /// node; NaN for nodes without markers.
    pub fn node_pressure(&self, m: &Markers, p: &[f64]) -> Vec<f64> {
        let mut acc = vec![(0.0, 0.0); self.nodes.len()];
        for k in 0..m.len().min(p.len()) {
            let a = m.area[k];
            if a <= 0.0 || norm(m.normal[k]) == 0.0 || !p[k].is_finite() {
                continue;
            }
            let mut put = |i: u32, w: f64| {
                let e = &mut acc[i as usize];
                e.0 += w * a * p[k];
                e.1 += w * a;
            };
            match m.at[k] {
                Anchor::Tri(nd, w) => (0..3).for_each(|j| put(nd[j], w[j])),
                Anchor::Seg(nd, s, _) => {
                    put(nd[0], 1.0 - s);
                    put(nd[1], s);
                }
                Anchor::Rigid(_) => {}
            }
        }
        acc.iter().map(|(s, w)| if *w > 0.0 { s / w } else { f64::NAN }).collect()
    }

    /// Nodal loads [N] of the resultant force `f` and torque `tq` (about the centroid `c`): distributed like a rigid
    /// body over the node weights, f_k = w_k (F/W + α × r_k) with J α = τ, so they add up to the resultant exactly.
    pub fn distribute(&self, f: V3, tq: V3) -> Vec<V3> {
        let ws: f64 = self.weight.iter().sum::<f64>().max(1e-300);
        let alpha = solve3_reg(self.j_tensor(self.c), tq);
        self.pos
            .iter()
            .zip(&self.weight)
            .map(|(x, w)| scale(add(scale(f, 1.0 / ws), cross(alpha, sub(*x, self.c))), *w))
            .collect()
    }

    /// Nodal buoyancy [N] in a fluid of density `rho` under the gravity `g`, at the current shape: solids from the
    /// hydrostatic pressure ρ g·(x − c) on the surface faces (the area must hold the whole surface), shells and line
    /// elements from the weight of the fluid displaced by their thickness / section.
    pub fn buoyancy(&self, rho: f64, g: V3) -> Vec<V3> {
        let mut out = vec![[0.0; 3]; self.nodes.len()];
        match self.kind {
            FlexKind::Solid => {
                for (tr, av) in &self.tris {
                    let r = tr.map(|k| self.ref_pos[k as usize]);
                    // winding relative to the outward normal, from the reference configuration
                    let s = if dot(cross(sub(r[1], r[0]), sub(r[2], r[0])), *av) < 0.0 { -1.0 } else { 1.0 };
                    let x = tr.map(|k| self.pos[k as usize]);
                    let na = scale(cross(sub(x[1], x[0]), sub(x[2], x[0])), 0.5 * s);
                    let p = x.map(|x| rho * dot(g, sub(x, self.c)));
                    let sum = p[0] + p[1] + p[2];
                    for k in 0..3 {
                        // consistent nodal load of a linearly varying pressure
                        let i = tr[k] as usize;
                        out[i] = sub(out[i], scale(na, (sum + p[k]) / 12.0));
                    }
                }
            }
            FlexKind::Shell => {
                let t = self.section.1;
                for (tr, _) in &self.tris {
                    let x = tr.map(|k| self.pos[k as usize]);
                    let vol = 0.5 * norm(cross(sub(x[1], x[0]), sub(x[2], x[0]))) * t;
                    for k in tr {
                        out[*k as usize] = sub(out[*k as usize], scale(g, rho * vol / 3.0));
                    }
                }
            }
            FlexKind::Line => {
                let (circ, wy, wz, _) = self.section;
                let a = if circ { 0.25 * PI * wy * wy } else { wy * wz };
                for s in &self.segs {
                    let vol = a * norm(sub(self.pos[s[1] as usize], self.pos[s[0] as usize]));
                    for k in s {
                        out[*k as usize] = sub(out[*k as usize], scale(g, 0.5 * rho * vol));
                    }
                }
            }
        }
        out
    }

    /// Whether the surface faces of a solid enclose a volume (their area vectors cancel).
    pub fn closed_surface(&self) -> bool {
        let (mut sum, mut total) = ([0.0; 3], 0.0);
        for (_, av) in &self.tris {
            sum = add(sum, *av);
            total += norm(*av);
        }
        norm(sum) <= 0.01 * total
    }

    /// Resultant of nodal loads: force and torque about the centroid.
    pub fn resultant(&self, f: &[V3]) -> (V3, V3) {
        let mut fs = [0.0; 3];
        let mut ts = [0.0; 3];
        for (x, fk) in self.pos.iter().zip(f) {
            fs = add(fs, *fk);
            ts = add(ts, cross(sub(*x, self.c), *fk));
        }
        (fs, ts)
    }

    /// Closed surface of the part in the reference configuration, relative to the reference centroid [m], for the
    /// voxelizer of the simplified coupling: the boundary faces of a solid, a shell as a slab `t` thick, line
    /// elements as prisms around their axes (at least `t` wide).
    pub fn closed_mesh(&self, t: f64) -> Vec<Tri> {
        let p = |k: u32| sub(self.ref_pos[k as usize], self.ref_c);
        let mut out = vec![];
        match self.kind {
            FlexKind::Solid => {
                for (tr, _) in &self.tris {
                    out.push([p(tr[0]), p(tr[1]), p(tr[2])]);
                }
            }
            FlexKind::Shell => {
                // vertex normals, top and bottom faces, side walls along the boundary edges
                let mut vn = vec![[0.0; 3]; self.nodes.len()];
                let mut edges: HashMap<(u32, u32), (u32, u32, u32)> = HashMap::new();
                for (tr, av) in &self.tris {
                    for k in 0..3 {
                        vn[tr[k] as usize] = add(vn[tr[k] as usize], *av);
                        let (a, b) = (tr[k], tr[(k + 1) % 3]);
                        let e = edges.entry((a.min(b), a.max(b))).or_insert((a, b, 0));
                        e.2 += 1;
                    }
                }
                let h = 0.5 * t;
                let top = |k: u32| add(p(k), scale(unit(vn[k as usize]), h));
                let bot = |k: u32| sub(p(k), scale(unit(vn[k as usize]), h));
                for (tr, _) in &self.tris {
                    out.push([top(tr[0]), top(tr[1]), top(tr[2])]);
                    out.push([bot(tr[0]), bot(tr[2]), bot(tr[1])]);
                }
                for (a, b, cnt) in edges.values() {
                    if *cnt == 1 {
                        out.push([top(*a), bot(*a), bot(*b)]);
                        out.push([top(*a), bot(*b), top(*b)]);
                    }
                }
            }
            FlexKind::Line => {
                let (circ, wy, wz, _) = self.section;
                let (ry, rz) =
                    if circ { (0.5 * wy.max(t), 0.5 * wy.max(t)) } else { (0.5 * wy.max(t), 0.5 * wz.max(t)) };
                let ns = if circ { 10 } else { 4 };
                for s in &self.segs {
                    let (a, b) = (p(s[0]), p(s[1]));
                    let (ey, ez) = self.section_axes(a, b);
                    let ring = |c: V3| -> Vec<V3> {
                        (0..ns)
                            .map(|k| {
                                let th = 2.0 * PI * (k as f64 + if circ { 0.0 } else { 0.5 }) / ns as f64;
                                let (cy, cz) =
                                    if circ { (th.cos(), th.sin()) } else { (th.cos().signum(), th.sin().signum()) };
                                add(c, add(scale(ey, ry * cy), scale(ez, rz * cz)))
                            })
                            .collect()
                    };
                    let (ra, rb) = (ring(a), ring(b));
                    for k in 0..ns {
                        let k1 = (k + 1) % ns;
                        out.push([ra[k], rb[k], rb[k1]]);
                        out.push([ra[k], rb[k1], ra[k1]]);
                        out.push([a, ra[k1], ra[k]]);
                        out.push([b, rb[k], rb[k1]]);
                    }
                }
            }
        }
        out
    }

    /// Intersection of the surface triangles (reference configuration) with the plane z = `z0`: per crossing triangle
    /// the barycentric coordinates of the two ends of its intersection segment.
    pub fn slice(&self, z0: f64) -> Vec<([u32; 3], [f64; 3], [f64; 3])> {
        let mut out = vec![];
        let span = self.ref_pos.iter().map(|p| p[2]).fold(f64::NEG_INFINITY, f64::max)
            - self.ref_pos.iter().map(|p| p[2]).fold(f64::INFINITY, f64::min);
        let eps = 1e-9 * span.max(1e-9);
        for (t, _) in &self.tris {
            // nodes exactly on the plane count as slightly above it (no doubled points)
            let d: [f64; 3] = std::array::from_fn(|k| {
                let v = self.ref_pos[t[k] as usize][2] - z0;
                if v.abs() < eps { eps } else { v }
            });
            let mut pts: Vec<[f64; 3]> = vec![];
            for (i, j) in [(0usize, 1usize), (1, 2), (2, 0)] {
                if d[i] * d[j] < 0.0 {
                    let l = d[i] / (d[i] - d[j]);
                    let mut w = [0.0; 3];
                    w[i] = 1.0 - l;
                    w[j] = l;
                    pts.push(w);
                }
            }
            if pts.len() == 2 {
                out.push((*t, pts[0], pts[1]));
            }
        }
        out
    }

    /// Closed outline in the x–y plane (relative to the reference centroid) for a 2D lattice of the simplified
    /// coupling: line elements forming one chain, or the cross-section of a shell, offset by half the section width (at
    /// least `t / 2`) to both sides; the largest loop of the cross-section of a solid with the plane z = `z0`.
    pub fn outline(&self, t: f64, z0: f64) -> Result<Vec<[f64; 2]>, String> {
        let rel = |q: V3| -> [f64; 2] { [q[0] - self.ref_c[0], q[1] - self.ref_c[1]] };
        let (p, r) = match self.kind {
            FlexKind::Line => {
                let chain = chain(&self.segs).ok_or_else(|| {
                    format!("{}: the line elements must form one unbranched chain for a 2D CFD domain", self.label)
                })?;
                (chain.iter().map(|k| rel(self.ref_pos[*k as usize])).collect::<Vec<_>>(), 0.5 * self.section.1.max(t))
            }
            _ => {
                let segs: Vec<[[f64; 2]; 2]> = self
                    .slice(z0)
                    .iter()
                    .map(|(tr, a, b)| {
                        let p3 =
                            [self.ref_pos[tr[0] as usize], self.ref_pos[tr[1] as usize], self.ref_pos[tr[2] as usize]];
                        [rel(bary(p3, *a)), rel(bary(p3, *b))]
                    })
                    .collect();
                let loops = join_segments(&segs);
                if loops.is_empty() {
                    return Err(format!(
                        "{}: the part does not cross the plane z = {} m of the 2D CFD domain",
                        self.label, z0
                    ));
                }
                if self.kind == FlexKind::Solid {
                    let area = |l: &Vec<[f64; 2]>| -> f64 {
                        (0..l.len())
                            .map(|i| l[i][0] * l[(i + 1) % l.len()][1] - l[(i + 1) % l.len()][0] * l[i][1])
                            .sum::<f64>()
                            .abs()
                    };
                    let best = loops
                        .into_iter()
                        .max_by(|a, b| area(a).partial_cmp(&area(b)).unwrap_or(std::cmp::Ordering::Equal))
                        .unwrap();
                    return Ok(best);
                }
                (loops.into_iter().max_by_key(|l| l.len()).unwrap(), 0.5 * t)
            }
        };
        let n = p.len();
        let mut left = vec![];
        let mut right = vec![];
        for i in 0..n {
            let a = p[i.saturating_sub(1)];
            let b = p[(i + 1).min(n - 1)];
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            let l = dx.hypot(dy).max(1e-300);
            let nrm = [-dy / l, dx / l];
            left.push([p[i][0] + r * nrm[0], p[i][1] + r * nrm[1]]);
            right.push([p[i][0] - r * nrm[0], p[i][1] - r * nrm[1]]);
        }
        right.reverse();
        left.extend(right);
        Ok(left)
    }

    /// Mean node displacement magnitude from the best-fit rigid motion (the elastic deformation) and the largest
    /// node displacement from the reference [m].
    pub fn deformation(&self) -> (f64, f64) {
        let ws: f64 = self.weight.iter().sum::<f64>().max(1e-300);
        let (mut el, mut mx) = (0.0, 0.0f64);
        for k in 0..self.nodes.len() {
            let rigid = add(self.c, qrot(self.q, sub(self.ref_pos[k], self.ref_c)));
            el += self.weight[k] * norm(sub(self.pos[k], rigid));
            mx = mx.max(norm(sub(self.pos[k], self.ref_pos[k])));
        }
        (el / ws, mx)
    }
}

/// The node indices of segments forming one open or closed chain, in order (None: branched or disconnected).
fn chain(segs: &[[u32; 2]]) -> Option<Vec<u32>> {
    let mut adj: HashMap<u32, Vec<u32>> = HashMap::new();
    for s in segs {
        adj.entry(s[0]).or_default().push(s[1]);
        adj.entry(s[1]).or_default().push(s[0]);
    }
    if adj.values().any(|v| v.len() > 2) {
        return None;
    }
    let start = adj.iter().find(|(_, v)| v.len() == 1).map(|(k, _)| *k).or_else(|| segs.first().map(|s| s[0]))?;
    let mut out = vec![start];
    let mut seen: std::collections::HashSet<u32> = [start].into_iter().collect();
    let mut prev: Option<u32> = None;
    let mut cur = start;
    while let Some(next) = adj.get(&cur).and_then(|v| v.iter().copied().find(|n| Some(*n) != prev)) {
        if !seen.insert(next) {
            break;
        }
        out.push(next);
        prev = Some(cur);
        cur = next;
    }
    (out.len() == adj.len()).then_some(out)
}

/// Joins 2D segments with coinciding ends into polylines (closed loops end without repeating their first point).
fn join_segments(segs: &[[[f64; 2]; 2]]) -> Vec<Vec<[f64; 2]>> {
    let ext = segs.iter().flatten().fold(0.0f64, |m, p| m.max(p[0].abs()).max(p[1].abs())).max(1e-12);
    let key = |p: [f64; 2]| -> (i64, i64) { ((p[0] / ext * 1e8).round() as i64, (p[1] / ext * 1e8).round() as i64) };
    let mut at: HashMap<(i64, i64), Vec<usize>> = HashMap::new();
    for (i, s) in segs.iter().enumerate() {
        at.entry(key(s[0])).or_default().push(i);
        at.entry(key(s[1])).or_default().push(i);
    }
    let mut used = vec![false; segs.len()];
    let mut out = vec![];
    // open polylines start at ends used once, then the closed loops
    let mut starts: Vec<usize> =
        (0..segs.len()).filter(|i| at[&key(segs[*i][0])].len() == 1 || at[&key(segs[*i][1])].len() == 1).collect();
    starts.extend(0..segs.len());
    for st in starts {
        if used[st] {
            continue;
        }
        used[st] = true;
        let s = segs[st];
        let (mut line, mut end) =
            if at[&key(s[1])].len() == 1 { (vec![s[1], s[0]], s[0]) } else { (vec![s[0], s[1]], s[1]) };
        while let Some(&nx) = at.get(&key(end)).and_then(|v| v.iter().find(|i| !used[**i])) {
            used[nx] = true;
            let q = segs[nx];
            end = if key(q[0]) == key(end) { q[1] } else { q[0] };
            if key(end) == key(line[0]) {
                break;
            }
            line.push(end);
        }
        if line.len() >= 2 {
            out.push(line);
        }
    }
    out
}

/// Volume, centroid and inertia tensor about the centroid (per unit density) of a closed triangle mesh (signed
/// tetrahedra from the origin; either orientation).
pub fn mass_props(mesh: &[Tri]) -> (f64, V3, [[f64; 3]; 3]) {
    let (mut v, mut c) = (0.0, [0.0; 3]);
    let mut s2 = [[0.0; 3]; 3]; // ∫ x_i x_j dV
    for t in mesh {
        let d = dot(t[0], cross(t[1], t[2])) / 6.0;
        v += d;
        c = add(c, scale(add(add(t[0], t[1]), t[2]), d / 4.0));
        for i in 0..3 {
            for j in 0..3 {
                let mut acc = 0.0;
                for a in 0..3 {
                    for b in 0..3 {
                        acc += t[a][i] * t[b][j] * if a == b { 2.0 } else { 1.0 };
                    }
                }
                s2[i][j] += d * acc / 20.0;
            }
        }
    }
    if v.abs() < 1e-300 {
        return (0.0, [0.0; 3], [[0.0; 3]; 3]);
    }
    // an inward-oriented mesh gives every integral the opposite sign
    let sg = v.signum();
    let v = v * sg;
    let c = scale(c, sg / v);
    let mut sm = [[0.0; 3]; 3]; // second moments about the centroid
    for i in 0..3 {
        for k in 0..3 {
            sm[i][k] = sg * s2[i][k] - v * c[i] * c[k];
        }
    }
    let tr = sm[0][0] + sm[1][1] + sm[2][2];
    let mut j = [[0.0; 3]; 3];
    for i in 0..3 {
        for k in 0..3 {
            j[i][k] = (if i == k { tr } else { 0.0 }) - sm[i][k];
        }
    }
    (v, c, j)
}

fn dot4(a: [f64; 4], b: [f64; 4]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

/// Unit eigenvector of the largest eigenvalue of a symmetric 4×4 matrix (cyclic Jacobi); `prev` when undetermined.
fn max_eigvec4(mut a: [[f64; 4]; 4], prev: [f64; 4]) -> [f64; 4] {
    let scale_a: f64 = a.iter().flatten().map(|x| x.abs()).fold(0.0, f64::max);
    if scale_a <= 1e-300 {
        return prev;
    }
    let mut v = [[0.0; 4]; 4];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..60 {
        let off: f64 = (0..4)
            .flat_map(|i| (0..4).filter(move |j| *j != i).map(move |j| (i, j)))
            .map(|(i, j)| a[i][j] * a[i][j])
            .sum();
        if off < 1e-28 * scale_a * scale_a {
            break;
        }
        for p in 0..3 {
            for q in p + 1..4 {
                if a[p][q].abs() < 1e-300 {
                    continue;
                }
                let th = 0.5 * (a[q][q] - a[p][p]) / a[p][q];
                let t = th.signum() / (th.abs() + (th * th + 1.0).sqrt());
                let t = if th == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..4 {
                    let (akp, akq) = (a[k][p], a[k][q]);
                    a[k][p] = c * akp - s * akq;
                    a[k][q] = s * akp + c * akq;
                }
                for k in 0..4 {
                    let (apk, aqk) = (a[p][k], a[q][k]);
                    a[p][k] = c * apk - s * aqk;
                    a[q][k] = s * apk + c * aqk;
                }
                for row in v.iter_mut() {
                    let (vkp, vkq) = (row[p], row[q]);
                    row[p] = c * vkp - s * vkq;
                    row[q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let i = (0..4).max_by(|x, y| a[*x][*x].partial_cmp(&a[*y][*y]).unwrap_or(std::cmp::Ordering::Equal)).unwrap_or(0);
    let e = [v[0][i], v[1][i], v[2][i], v[3][i]];
    let l = dot4(e, e).sqrt();
    if l > 0.0 { e.map(|x| x / l) } else { prev }
}

/// Solves J x = b for a symmetric positive semi-definite J, regularized (J + ε·tr(J)·I) so that directions without
/// stiffness (the axis of a straight line of nodes) get no rotation.
fn solve3_reg(j: [[f64; 3]; 3], b: V3) -> V3 {
    let tr = j[0][0] + j[1][1] + j[2][2];
    if tr <= 1e-300 {
        return [0.0; 3];
    }
    let det3 = |m: [[f64; 3]; 3]| -> f64 {
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    };
    let scale3 = (tr / 3.0).powi(3);
    let m = if det3(j).abs() > 1e-12 * scale3 {
        j
    } else {
        let eps = 1e-6 * tr;
        [[j[0][0] + eps, j[0][1], j[0][2]], [j[1][0], j[1][1] + eps, j[1][2]], [j[2][0], j[2][1], j[2][2] + eps]]
    };
    let det = det3(m);
    if det.abs() < 1e-300 {
        return [0.0; 3];
    }
    let col = |k: usize| -> f64 {
        let mut c = m;
        for r in 0..3 {
            c[r][k] = b[r];
        }
        det3(c)
    };
    [col(0) / det, col(1) / det, col(2) / det]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set_of(nodes: Vec<i32>, pos: Vec<V3>, facets: Vec<(Vec<i32>, V3)>, dim: u8) -> NodeSet {
        NodeSet {
            label: "t".into(),
            nodes,
            pos,
            mp: None,
            rot: false,
            scalar: false,
            facets,
            facet_elems: vec![],
            elems: vec![],
            node_vol: vec![],
            thermal: false,
            center: [0.0; 3],
            part_dim: dim,
            segs: vec![],
            section: None,
        }
    }

    #[test]
    fn markers_cover_area_and_fit_rotation() {
        // unit square plate of two triangles
        let pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let set = set_of(vec![10, 11, 12, 13], pos.clone(), vec![(vec![10, 11, 12, 13], [0.0, 0.0, 1.0])], 2);
        let st: Vec<[f64; 13]> =
            pos.iter().map(|p| [p[0], p[1], p[2], 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).collect();
        let mut f = Flex::new(&set, &st).unwrap();
        let m = f.markers(0.1, true, 0.1, 0.0);
        let a: f64 = m.area.iter().sum();
        assert!((a - 1.0).abs() < 1e-9);
        // rotate by 90° about z and translate: the fit recovers it, and ω from v = ω × r
        let q = super::super::geom::qaxis([0.0, 0.0, 1.0], 0.5 * PI);
        let w = [0.0, 0.0, 2.0];
        let st2: Vec<[f64; 13]> = pos
            .iter()
            .map(|p| {
                let r = qrot(q, sub(*p, [0.5, 0.5, 0.0]));
                let x = add(r, [3.0, 0.0, 0.0]);
                let v = cross(w, r);
                [x[0], x[1], x[2], v[0], v[1], v[2], 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            })
            .collect();
        f.update(&st2);
        assert!(norm(sub(f.c, [3.0, 0.0, 0.0])) < 1e-9);
        assert!(dot4(f.q, q).abs() > 1.0 - 1e-9);
        assert!(norm(sub(f.w, w)) < 1e-4);
        // the distribution reproduces force and torque
        let (fr, tr) = f.resultant(&f.distribute([1.0, 2.0, 3.0], [0.0, 0.0, 0.5]));
        assert!(norm(sub(fr, [1.0, 2.0, 3.0])) < 1e-9);
        assert!(norm(sub(tr, [0.0, 0.0, 0.5])) < 1e-5);
        // marker forces gathered to the nodes keep the total
        let mf: Vec<V3> = (0..m.len()).map(|_| [0.0, 0.0, 1.0]).collect();
        let nf = f.gather(&m, &mf);
        let s: f64 = nf.iter().map(|x| x[2]).sum();
        assert!((s - m.len() as f64).abs() < 1e-9);
    }

    #[test]
    fn box_mass_props() {
        let m = super::super::geom::box_mesh([2.0, 1.0, 1.0]);
        let (v, c, j) = mass_props(&m);
        assert!((v - 2.0).abs() < 1e-9);
        assert!(norm(c) < 1e-9);
        // I_xx = V (b² + c²)/12 = 2·2/12
        assert!((j[0][0] - 2.0 * 2.0 / 12.0).abs() < 1e-9);
        assert!((j[1][1] - 2.0 * 5.0 / 12.0).abs() < 1e-9);
    }

    #[test]
    fn chain_order() {
        assert_eq!(chain(&[[2, 1], [0, 1], [2, 3]]).map(|c| c.len()), Some(4));
        assert!(chain(&[[0, 1], [0, 2], [0, 3]]).is_none());
    }

    #[test]
    fn line_2d_resolved_and_thin_markers() {
        let pos = vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]];
        let st: Vec<[f64; 13]> =
            pos.iter().map(|p| [p[0], p[1], p[2], 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).collect();
        let make_line = |wy: f64| -> Flex {
            let mut set = set_of(vec![0, 1, 2], pos.clone(), vec![], 1);
            set.rot = true;
            set.segs = vec![[0, 1], [1, 2]];
            set.section = Some((false, wy, 1.0, [0.0, 1.0, 0.0]));
            Flex::new(&set, &st).unwrap()
        };

        // Resolved 2D beam (wy = 0.02 >= 1.5 * h = 0.003): closed perimeter 2*L + 2*wy, zero net normal area.
        let fx = make_line(0.02);
        let mk = fx.markers(0.002, false, 0.004, 0.0);
        let perim: f64 = mk.area.iter().sum();
        assert!((perim - (2.0 * 0.2 + 2.0 * 0.02)).abs() < 1e-9);
        let mut net_an = [0.0; 3];
        for (a, n) in mk.area.iter().zip(&mk.normal) {
            net_an = add(net_an, scale(*n, *a));
        }
        assert!(norm(net_an) < 1e-9);
        assert!(mk.normal.iter().any(|n| (n[1] - 1.0).abs() < 1e-9));
        assert!(mk.normal.iter().any(|n| (n[1] + 1.0).abs() < 1e-9));
        assert!(mk.normal.iter().any(|n| (n[0] - 1.0).abs() < 1e-9));
        assert!(mk.normal.iter().any(|n| (n[0] + 1.0).abs() < 1e-9));

        // Thin/unresolved 2D filament (wy = 0.001 < 1.5 * h = 0.003): centerline fallback with zero normals.
        let fx_thin = make_line(0.001);
        let mk_thin = fx_thin.markers(0.002, false, 0.004, 0.0);
        let len_thin: f64 = mk_thin.area.iter().sum();
        assert!((len_thin - 0.2).abs() < 1e-9);
        assert!(mk_thin.normal.iter().all(|n| norm(*n) == 0.0));
    }
}
