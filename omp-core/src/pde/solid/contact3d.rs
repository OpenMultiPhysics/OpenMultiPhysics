//! 3D tied/bonded structural and thermal-conductance surface-to-surface interface contact
//! between matching or non-matching 3D `Tet4` / `Hex8` boundary meshes.
//!
//! Formulation (Puso & Laursen 2004, CMAME 193, 601–629; Farrell & Maddison 2011, CMAME 200,
//! 89–100; Wohlmuth 2000, SINUM 38):
//! * Each slave surface triangle/quad face is projected into its local tangent plane `(e1, e2, n)`
//!   and clipped via Sutherland–Hodgman against nearby master triangles within `max_gap`,
//!   triangulating the overlap polygon and integrating with exact polynomial quadrature (6-point
//!   degree-4 Dunavant rule).
//! * **Thermal contact conductance**:
//!   `K_{T,c} = \int_{\Gamma_c} h_c (N_A - N_B)^T (N_A - N_B)\,d\Gamma`,
//!   which is symmetric positive semi-definite and preserves exact flux balance
//!   `\sum q_A + \sum q_B = 0` across non-matching meshes.
//! * **Structural tied coupling**:
//!   - Consistent SPD surface penalty:
//!     `K_{u,c} = \int_{\Gamma_c} (N_A - N_B)^T [\epsilon_n (n \otimes n) + \epsilon_t (I - n \otimes n)] (N_A - N_B)\,d\Gamma`,
//!     compatible directly with SPD Cholesky refactorization in staggered thermo-elastoplasticity.
//!   - Exact mortar Lagrange multipliers `(D, M)` (`mortar_matrices()` / `solve_tied_mortar()`),
//!     enforcing `\int_{\Gamma_c} N_A (u_A - u_B)\,d\Gamma = 0` without penalty tuning.

use super::solid2d::Trips;
use crate::pde::direct::{DirectSolver, Reduction};

/// A 3D boundary face on a contact surface (`Tri3` for `Tet4`, `Quad4` for `Hex8`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContactFace3d {
    Tri([usize; 3]),
    Quad([usize; 4]),
}

impl ContactFace3d {
    pub fn nodes(&self) -> &[usize] {
        match self {
            ContactFace3d::Tri(n) => n,
            ContactFace3d::Quad(n) => n,
        }
    }

    fn split_tris(&self) -> ([usize; 3], Option<[usize; 3]>) {
        match *self {
            ContactFace3d::Tri(t) => (t, None),
            ContactFace3d::Quad([a, b, c, d]) => ([a, b, c], Some([a, c, d])),
        }
    }
}

/// One quadrature point on a clipped 3D mortar interface overlap sub-triangle.
#[derive(Clone, Debug)]
pub struct MortarGp3d {
    /// Slave face node indices (3 for Tri3, 4 for Quad4).
    pub slave_nodes: [usize; 4],
    pub slave_n: usize,
    /// Slave shape-function values `N_A` at `x_s`.
    pub ns: [f64; 4],
    /// Master face node indices (3 for Tri3, 4 for Quad4).
    pub master_nodes: [usize; 4],
    pub master_n: usize,
    /// Master shape-function values `N_B` at projected point `x_m`.
    pub nm: [f64; 4],
    /// Integration weight `area * w_q` [m²].
    pub w: f64,
    /// Integration point on the slave surface [m].
    pub x: [f64; 3],
    /// Unit normal of the slave triangle [m/m].
    pub normal: [f64; 3],
    /// Signed normal distance `(x_m - x_s) · normal` [m].
    pub gap: f64,
}

/// Mortar coupling matrices `D` and `M` for exact Lagrange multiplier tied contact.
#[derive(Clone, Debug)]
pub struct MortarMatrices3D {
    /// Distinct slave surface node IDs (row ordering).
    pub slave_nodes: Vec<usize>,
    /// Per slave node index `j`: `(slave_node_id, D_jk)`.
    pub d: Vec<Vec<(usize, f64)>>,
    /// Per slave node index `j`: `(master_node_id, M_jl)`.
    pub m: Vec<Vec<(usize, f64)>>,
    /// Integrated nodal area `A_j = \sum_k D_{jk}` [m²].
    pub area: Vec<f64>,
    /// Whether slave node `j` has non-negligible master coverage.
    pub covered: Vec<bool>,
}

/// Converged solution from [`BondedContact3D::solve_tied_mortar`].
#[derive(Clone, Debug)]
pub struct MortarTiedSolution3D {
    pub u: Vec<f64>,
    /// Nodal contact traction `[tx, ty, tz]` [Pa] per slave node in `MortarMatrices3D::slave_nodes`.
    pub lambda_pa: Vec<[f64; 3]>,
    pub slave_nodes: Vec<usize>,
    pub max_jump_m: f64,
}

/// 3D surface-to-surface tied/bonded structural and thermal-conductance contact pair.
#[derive(Clone, Debug)]
pub struct BondedContact3D {
    pub gps: Vec<MortarGp3d>,
    pub slave_nodes: Vec<usize>,
    pub total_area_m2: f64,
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn add3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn scale3(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn len3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

fn tri_frame(a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> Option<([f64; 3], [f64; 3], [f64; 3], [f64; 3])> {
    let ab = sub3(b, a);
    let ac = sub3(c, a);
    let n_raw = cross3(ab, ac);
    let n_len = len3(n_raw);
    if n_len <= 1e-24 {
        return None;
    }
    let n = scale3(n_raw, 1.0 / n_len);
    let e1_len = len3(ab);
    if e1_len <= 1e-24 {
        return None;
    }
    let e1 = scale3(ab, 1.0 / e1_len);
    let e2 = cross3(n, e1);
    Some((a, e1, e2, n))
}

/// Sutherland-Hodgman clipping of convex 2D `subject` polygon against CCW convex `clip_poly`.
fn clip_polygon_2d(subject: &[[f64; 2]], clip_poly: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let signed_area = |poly: &[[f64; 2]]| -> f64 {
        let mut s = 0.0;
        for i in 0..poly.len() {
            let p = poly[i];
            let q = poly[(i + 1) % poly.len()];
            s += p[0] * q[1] - q[0] * p[1];
        }
        0.5 * s
    };
    let mut clip = clip_poly.to_vec();
    if signed_area(&clip) < 0.0 {
        clip.reverse();
    }
    let inside = |p: [f64; 2], a: [f64; 2], b: [f64; 2]| -> bool {
        (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= -1e-13
    };
    let intersect = |p1: [f64; 2], p2: [f64; 2], a: [f64; 2], b: [f64; 2]| -> [f64; 2] {
        let dc = [a[0] - b[0], a[1] - b[1]];
        let dp = [p1[0] - p2[0], p1[1] - p2[1]];
        let n1 = a[0] * b[1] - a[1] * b[0];
        let n2 = p1[0] * p2[1] - p1[1] * p2[0];
        let den = dc[0] * dp[1] - dc[1] * dp[0];
        if den.abs() < 1e-30 {
            p1
        } else {
            [(n1 * dp[0] - n2 * dc[0]) / den, (n1 * dp[1] - n2 * dc[1]) / den]
        }
    };

    let mut output = subject.to_vec();
    if signed_area(&output) < 0.0 {
        output.reverse();
    }
    for i in 0..clip.len() {
        let a = clip[i];
        let b = clip[(i + 1) % clip.len()];
        let inp = std::mem::take(&mut output);
        if inp.is_empty() {
            break;
        }
        let mut s = *inp.last().unwrap();
        for &e in &inp {
            if inside(e, a, b) {
                if !inside(s, a, b) {
                    output.push(intersect(s, e, a, b));
                }
                output.push(e);
            } else if inside(s, a, b) {
                output.push(intersect(s, e, a, b));
            }
            s = e;
        }
    }
    output
}

fn bary_tri_3d(p: [f64; 3], v: [[f64; 3]; 3]) -> [f64; 3] {
    let e0 = sub3(v[1], v[0]);
    let e1 = sub3(v[2], v[0]);
    let e2 = sub3(p, v[0]);
    let d00 = dot3(e0, e0);
    let d01 = dot3(e0, e1);
    let d11 = dot3(e1, e1);
    let d20 = dot3(e2, e0);
    let d21 = dot3(e2, e1);
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() < 1e-30 {
        return [1.0 / 3.0; 3];
    }
    let l1 = (d11 * d20 - d01 * d21) / denom;
    let l2 = (d00 * d21 - d01 * d20) / denom;
    [1.0 - l1 - l2, l1, l2]
}

fn eval_face_shape(nodes: &[[f64; 3]], face: &ContactFace3d, p: [f64; 3], e1: [f64; 3], e2: [f64; 3]) -> ([usize; 4], usize, [f64; 4]) {
    match *face {
        ContactFace3d::Tri(t) => {
            let l = bary_tri_3d(p, [nodes[t[0]], nodes[t[1]], nodes[t[2]]]);
            ([t[0], t[1], t[2], 0], 3, [l[0], l[1], l[2], 0.0])
        }
        ContactFace3d::Quad(q) => {
            // Invert bilinear map x(xi, eta) projected onto tangent plane (e1, e2)
            let p2 = [dot3(p, e1), dot3(p, e2)];
            let q2: [[f64; 2]; 4] = q.map(|idx| [dot3(nodes[idx], e1), dot3(nodes[idx], e2)]);
            let (mut xi, mut eta) = (0.0_f64, 0.0_f64);
            for _ in 0..10 {
                let n = [
                    0.25 * (1.0 - xi) * (1.0 - eta),
                    0.25 * (1.0 + xi) * (1.0 - eta),
                    0.25 * (1.0 + xi) * (1.0 + eta),
                    0.25 * (1.0 - xi) * (1.0 + eta),
                ];
                let dxi = [
                    -0.25 * (1.0 - eta),
                    0.25 * (1.0 - eta),
                    0.25 * (1.0 + eta),
                    -0.25 * (1.0 + eta),
                ];
                let deta = [
                    -0.25 * (1.0 - xi),
                    -0.25 * (1.0 + xi),
                    0.25 * (1.0 + xi),
                    0.25 * (1.0 - xi),
                ];
                let mut rx = -p2[0];
                let mut ry = -p2[1];
                let (mut j00, mut j01, mut j10, mut j11) = (0.0, 0.0, 0.0, 0.0);
                for a in 0..4 {
                    rx += n[a] * q2[a][0];
                    ry += n[a] * q2[a][1];
                    j00 += dxi[a] * q2[a][0];
                    j01 += deta[a] * q2[a][0];
                    j10 += dxi[a] * q2[a][1];
                    j11 += deta[a] * q2[a][1];
                }
                let det = j00 * j11 - j01 * j10;
                if det.abs() < 1e-24 {
                    break;
                }
                let dx = (j11 * rx - j01 * ry) / det;
                let dy = (-j10 * rx + j00 * ry) / det;
                xi = (xi - dx).clamp(-1.05, 1.05);
                eta = (eta - dy).clamp(-1.05, 1.05);
                if dx.hypot(dy) < 1e-13 {
                    break;
                }
            }
            let n = [
                0.25 * (1.0 - xi) * (1.0 - eta),
                0.25 * (1.0 + xi) * (1.0 - eta),
                0.25 * (1.0 + xi) * (1.0 + eta),
                0.25 * (1.0 - xi) * (1.0 + eta),
            ];
            (q, 4, n)
        }
    }
}

/// 6-point degree-4 Dunavant quadrature on the unit triangle (exact for products of bilinear shapes).
const TRI_GP6: [([f64; 3], f64); 6] = [
    ([0.816_847_572_980_459, 0.091_576_213_509_771, 0.091_576_213_509_771], 0.109_951_743_655_322),
    ([0.091_576_213_509_771, 0.816_847_572_980_459, 0.091_576_213_509_771], 0.109_951_743_655_322),
    ([0.091_576_213_509_771, 0.091_576_213_509_771, 0.816_847_572_980_459], 0.109_951_743_655_322),
    ([0.108_103_018_168_070, 0.445_948_490_915_965, 0.445_948_490_915_965], 0.223_381_589_678_011),
    ([0.445_948_490_915_965, 0.108_103_018_168_070, 0.445_948_490_915_965], 0.223_381_589_678_011),
    ([0.445_948_490_915_965, 0.445_948_490_915_965, 0.108_103_018_168_070], 0.223_381_589_678_011),
];

fn face_aabb(nodes: &[[f64; 3]], face: &ContactFace3d, pad: f64) -> ([f64; 3], [f64; 3]) {
    let mut bmin = [f64::INFINITY; 3];
    let mut bmax = [f64::NEG_INFINITY; 3];
    for &idx in face.nodes() {
        let p = nodes[idx];
        for k in 0..3 {
            bmin[k] = bmin[k].min(p[k] - pad);
            bmax[k] = bmax[k].max(p[k] + pad);
        }
    }
    (bmin, bmax)
}

#[inline]
fn aabb_overlap(a0: [f64; 3], a1: [f64; 3], b0: [f64; 3], b1: [f64; 3]) -> bool {
    a0[0] <= b1[0] && a1[0] >= b0[0] && a0[1] <= b1[1] && a1[1] >= b0[1] && a0[2] <= b1[2] && a1[2] >= b0[2]
}

impl BondedContact3D {
    /// Builds a 3D bonded/tied surface-to-surface mortar interface between `slave` and `master`
    /// boundary face lists using polygon clipping on each slave triangle tangent plane.
    pub fn new(
        nodes: &[[f64; 3]],
        slave: &[ContactFace3d],
        master: &[ContactFace3d],
        max_gap: f64,
    ) -> Result<Self, String> {
        if slave.is_empty() || master.is_empty() {
            return Err("3D bonded contact requires non-empty slave and master face lists".into());
        }
        let gap_lim = if max_gap.is_finite() && max_gap > 0.0 { max_gap } else { 1e-4 };
        let master_aabbs: Vec<([f64; 3], [f64; 3])> = master.iter().map(|f| face_aabb(nodes, f, gap_lim)).collect();

        let mut slave_set = std::collections::BTreeSet::new();
        for f in slave {
            for &n in f.nodes() {
                slave_set.insert(n);
            }
        }
        let slave_nodes: Vec<usize> = slave_set.into_iter().collect();

        let mut gps = Vec::new();
        let mut total_area_m2 = 0.0;

        for sf in slave {
            let saabb = face_aabb(nodes, sf, gap_lim);
            let (st0, st1_opt) = sf.split_tris();
            let s_tris: Vec<[usize; 3]> = [Some(st0), st1_opt].into_iter().flatten().collect();

            for st in s_tris {
                let p_s = [nodes[st[0]], nodes[st[1]], nodes[st[2]]];
                let Some((origin, e1, e2, ns)) = tri_frame(p_s[0], p_s[1], p_s[2]) else {
                    continue;
                };
                let s_poly2: [[f64; 2]; 3] = p_s.map(|p| {
                    let d = sub3(p, origin);
                    [dot3(d, e1), dot3(d, e2)]
                });

                for (mi, mf) in master.iter().enumerate() {
                    if !aabb_overlap(saabb.0, saabb.1, master_aabbs[mi].0, master_aabbs[mi].1) {
                        continue;
                    }
                    let (mt0, mt1_opt) = mf.split_tris();
                    let m_tris: Vec<[usize; 3]> = [Some(mt0), mt1_opt].into_iter().flatten().collect();

                    for mt in m_tris {
                        let p_m = [nodes[mt[0]], nodes[mt[1]], nodes[mt[2]]];
                        let Some((_, _, _, nm)) = tri_frame(p_m[0], p_m[1], p_m[2]) else {
                            continue;
                        };
                        let cos_ang = dot3(ns, nm);
                        if cos_ang.abs() < 0.5 {
                            continue;
                        }
                        let m_poly2: [[f64; 2]; 3] = p_m.map(|p| {
                            let d = sub3(p, origin);
                            [dot3(d, e1), dot3(d, e2)]
                        });
                        let clipped = clip_polygon_2d(&s_poly2, &m_poly2);
                        if clipped.len() < 3 {
                            continue;
                        }
                        let p0 = clipped[0];
                        for k in 1..(clipped.len() - 1) {
                            let p1 = clipped[k];
                            let p2 = clipped[k + 1];
                            let sub_area = 0.5
                                * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]))
                                    .abs();
                            if sub_area <= 1e-18 {
                                continue;
                            }
                            for &(b, wq) in &TRI_GP6 {
                                let q2 = [
                                    b[0] * p0[0] + b[1] * p1[0] + b[2] * p2[0],
                                    b[0] * p0[1] + b[1] * p1[1] + b[2] * p2[1],
                                ];
                                let xs = add3(origin, add3(scale3(e1, q2[0]), scale3(e2, q2[1])));
                                // Project xs along ns onto master triangle plane
                                let gap = dot3(sub3(p_m[0], xs), nm) / cos_ang;
                                if gap.abs() > gap_lim {
                                    continue;
                                }
                                let xm = add3(xs, scale3(ns, gap));
                                let (sn, s_cnt, n_s) = eval_face_shape(nodes, sf, xs, e1, e2);
                                let (mn, m_cnt, n_m) = eval_face_shape(nodes, mf, xm, e1, e2);
                                let w = sub_area * wq;
                                total_area_m2 += w;
                                gps.push(MortarGp3d {
                                    slave_nodes: sn,
                                    slave_n: s_cnt,
                                    ns: n_s,
                                    master_nodes: mn,
                                    master_n: m_cnt,
                                    nm: n_m,
                                    w,
                                    x: xs,
                                    normal: ns,
                                    gap,
                                });
                            }
                        }
                    }
                }
            }
        }

        Ok(Self {
            gps,
            slave_nodes,
            total_area_m2,
        })
    }

    /// Convenience constructor from `Tri3` slave and master surfaces.
    pub fn new_tri(
        nodes: &[[f64; 3]],
        slave_tris: &[[usize; 3]],
        master_tris: &[[usize; 3]],
        max_gap: f64,
    ) -> Result<Self, String> {
        let s: Vec<ContactFace3d> = slave_tris.iter().copied().map(ContactFace3d::Tri).collect();
        let m: Vec<ContactFace3d> = master_tris.iter().copied().map(ContactFace3d::Tri).collect();
        Self::new(nodes, &s, &m, max_gap)
    }

    /// Convenience constructor from `Quad4` slave and master surfaces.
    pub fn new_quad(
        nodes: &[[f64; 3]],
        slave_quads: &[[usize; 4]],
        master_quads: &[[usize; 4]],
        max_gap: f64,
    ) -> Result<Self, String> {
        let s: Vec<ContactFace3d> = slave_quads.iter().copied().map(ContactFace3d::Quad).collect();
        let m: Vec<ContactFace3d> = master_quads.iter().copied().map(ContactFace3d::Quad).collect();
        Self::new(nodes, &s, &m, max_gap)
    }

    /// Total bonded overlap area [m²].
    pub fn area(&self) -> f64 {
        self.total_area_m2
    }

    /// Thermal contact conductance matrix triplets on nodal temperature DOFs (`0..n_nodes`):
    /// `h_c * \int_{\Gamma_c} (T_A - T_B)(v_A - v_B)\,d\Gamma` [W/K].
    pub fn thermal_conductance(&self, h_c: f64) -> Trips {
        self.thermal_conductance_fn(&|_, _| h_c)
    }

    /// Spatially/gap-dependent thermal contact conductance triplets (`h_fn(x, gap)` in W/(m²·K)).
    pub fn thermal_conductance_fn(&self, h_fn: &dyn Fn([f64; 3], f64) -> f64) -> Trips {
        let mut trips = Vec::with_capacity(self.gps.len() * 64);
        for g in &self.gps {
            let h = h_fn(g.x, g.gap);
            if h <= 0.0 {
                continue;
            }
            let hw = h * g.w;
            let mut ids = [0usize; 8];
            let mut c = [0.0_f64; 8];
            let mut n = 0usize;
            for a in 0..g.slave_n {
                ids[n] = g.slave_nodes[a];
                c[n] = g.ns[a];
                n += 1;
            }
            for b in 0..g.master_n {
                ids[n] = g.master_nodes[b];
                c[n] = -g.nm[b];
                n += 1;
            }
            for i in 0..n {
                for j in 0..n {
                    let v = hw * c[i] * c[j];
                    if v != 0.0 {
                        trips.push((ids[i] as u32, ids[j] as u32, v));
                    }
                }
            }
        }
        trips
    }

    /// Returns `(q_slave_to_master_w, q_jump_diss_w)` across the interface from temperature vector `temp`.
    pub fn interface_heat_flux(&self, h_c: f64, temp: &[f64]) -> (f64, f64) {
        let mut q = 0.0;
        let mut diss = 0.0;
        for g in &self.gps {
            let mut ta = 0.0;
            for a in 0..g.slave_n {
                ta += g.ns[a] * temp[g.slave_nodes[a]];
            }
            let mut tb = 0.0;
            for b in 0..g.master_n {
                tb += g.nm[b] * temp[g.master_nodes[b]];
            }
            let jump = ta - tb;
            q += h_c * jump * g.w;
            diss += h_c * jump * jump * g.w;
        }
        (q, diss)
    }

    /// SPD consistent surface-to-surface tied penalty stiffness triplets on 3D displacement DOFs
    /// (`3*node + c`) with normal penalty `penalty_n` and tangential penalty `penalty_t` [Pa/m = N/m³].
    pub fn structural_penalty(&self, penalty_n: f64, penalty_t: f64) -> Trips {
        let mut trips = Vec::with_capacity(self.gps.len() * 256);
        for g in &self.gps {
            let nrm = g.normal;
            // Penalty tensor P = eps_n (n \otimes n) + eps_t (I - n \otimes n)
            let mut p = [[0.0_f64; 3]; 3];
            for r in 0..3 {
                for s in 0..3 {
                    let kron = if r == s { 1.0 } else { 0.0 };
                    p[r][s] = (penalty_n * nrm[r] * nrm[s] + penalty_t * (kron - nrm[r] * nrm[s])) * g.w;
                }
            }
            let mut nodes = [0usize; 8];
            let mut c = [0.0_f64; 8];
            let mut count = 0usize;
            for a in 0..g.slave_n {
                nodes[count] = g.slave_nodes[a];
                c[count] = g.ns[a];
                count += 1;
            }
            for b in 0..g.master_n {
                nodes[count] = g.master_nodes[b];
                c[count] = -g.nm[b];
                count += 1;
            }
            for i in 0..count {
                for j in 0..count {
                    let cij = c[i] * c[j];
                    if cij == 0.0 {
                        continue;
                    }
                    let di = 3 * nodes[i];
                    let dj = 3 * nodes[j];
                    for r in 0..3 {
                        for s in 0..3 {
                            let val = cij * p[r][s];
                            if val != 0.0 {
                                trips.push(((di + r) as u32, (dj + s) as u32, val));
                            }
                        }
                    }
                }
            }
        }
        trips
    }

    /// Accumulates consistent tied penalty internal nodal forces `K_{u,c} * u` into `f_out`.
    pub fn structural_penalty_residual(&self, penalty_n: f64, penalty_t: f64, u: &[f64], f_out: &mut [f64]) {
        for g in &self.gps {
            let mut du = [0.0_f64; 3];
            for a in 0..g.slave_n {
                let id = g.slave_nodes[a];
                for c in 0..3 {
                    du[c] += g.ns[a] * u[3 * id + c];
                }
            }
            for b in 0..g.master_n {
                let id = g.master_nodes[b];
                for c in 0..3 {
                    du[c] -= g.nm[b] * u[3 * id + c];
                }
            }
            let nrm = g.normal;
            let un = dot3(du, nrm);
            let mut trac = [0.0_f64; 3];
            for c in 0..3 {
                let ut_c = du[c] - un * nrm[c];
                trac[c] = (penalty_n * un * nrm[c] + penalty_t * ut_c) * g.w;
            }
            for a in 0..g.slave_n {
                let id = g.slave_nodes[a];
                for c in 0..3 {
                    f_out[3 * id + c] += g.ns[a] * trac[c];
                }
            }
            for b in 0..g.master_n {
                let id = g.master_nodes[b];
                for c in 0..3 {
                    f_out[3 * id + c] -= g.nm[b] * trac[c];
                }
            }
        }
    }

    /// Elastic penalty strain energy `0.5 * u^T K_{u,c} u` [J].
    pub fn structural_penalty_energy(&self, penalty_n: f64, penalty_t: f64, u: &[f64]) -> f64 {
        let mut e = 0.0;
        for g in &self.gps {
            let mut du = [0.0_f64; 3];
            for a in 0..g.slave_n {
                let id = g.slave_nodes[a];
                for c in 0..3 {
                    du[c] += g.ns[a] * u[3 * id + c];
                }
            }
            for b in 0..g.master_n {
                let id = g.master_nodes[b];
                for c in 0..3 {
                    du[c] -= g.nm[b] * u[3 * id + c];
                }
            }
            let un = dot3(du, g.normal);
            let ut2 = (dot3(du, du) - un * un).max(0.0);
            e += 0.5 * (penalty_n * un * un + penalty_t * ut2) * g.w;
        }
        e
    }

    /// Assembles standard mortar coupling matrices `D` and `M` for exact Lagrange multiplier tied contact.
    pub fn mortar_matrices(&self) -> MortarMatrices3D {
        let n_s = self.slave_nodes.len();
        let mut node_to_local = std::collections::HashMap::with_capacity(n_s);
        for (idx, &nid) in self.slave_nodes.iter().enumerate() {
            node_to_local.insert(nid, idx);
        }
        let mut d: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_s];
        let mut m: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_s];

        let add_entry = |row: &mut Vec<(usize, f64)>, col: usize, val: f64| {
            if let Some(e) = row.iter_mut().find(|x| x.0 == col) {
                e.1 += val;
            } else {
                row.push((col, val));
            }
        };

        for g in &self.gps {
            for a in 0..g.slave_n {
                let j = node_to_local[&g.slave_nodes[a]];
                let phi = g.ns[a] * g.w;
                for b in 0..g.slave_n {
                    add_entry(&mut d[j], g.slave_nodes[b], phi * g.ns[b]);
                }
                for b in 0..g.master_n {
                    add_entry(&mut m[j], g.master_nodes[b], phi * g.nm[b]);
                }
            }
        }
        let area: Vec<f64> = d.iter().map(|r| r.iter().map(|e| e.1).sum()).collect();
        let mean_area = if n_s > 0 { area.iter().sum::<f64>() / n_s as f64 } else { 0.0 };
        let covered = area.iter().map(|&a| a > 1e-6 * mean_area.max(1e-24)).collect();

        MortarMatrices3D {
            slave_nodes: self.slave_nodes.clone(),
            d,
            m,
            area,
            covered,
        }
    }

    /// Solves exact tied contact `K u + G^T lambda = f, G u = 0` via mortar Lagrange multipliers
    /// using LU factorization.
    pub fn solve_tied_mortar(
        &self,
        ndof: usize,
        k_trips: &[(u32, u32, f64)],
        rhs: &[f64],
        fixed: &[(usize, f64)],
    ) -> Result<MortarTiedSolution3D, String> {
        let mats = self.mortar_matrices();
        let mut is_fixed = vec![false; ndof];
        let mut u_full = vec![0.0_f64; ndof];
        for &(dof, val) in fixed {
            if dof < ndof {
                is_fixed[dof] = true;
                u_full[dof] = val;
            }
        }
        let red = Reduction::new(&is_fixed);
        let nf = red.n_free();
        let mut kt = red.restrict(k_trips);
        let mut rhs_free = red.lifted_rhs(k_trips, rhs, &u_full);

        // Active constraint rows (slave_local_idx, component 0..3)
        let mut active_rows: Vec<(usize, usize, Vec<(usize, f64)>, f64)> = Vec::new();
        for j in 0..mats.slave_nodes.len() {
            if !mats.covered[j] {
                continue;
            }
            for comp in 0..3 {
                let mut row_free = Vec::new();
                let mut g_fixed = 0.0;
                for &(nid, val) in &mats.d[j] {
                    let dof = 3 * nid + comp;
                    if red.map[dof] != u32::MAX {
                        row_free.push((red.map[dof] as usize, val));
                    } else {
                        g_fixed += val * u_full[dof];
                    }
                }
                for &(nid, val) in &mats.m[j] {
                    let dof = 3 * nid + comp;
                    if red.map[dof] != u32::MAX {
                        row_free.push((red.map[dof] as usize, -val));
                    } else {
                        g_fixed -= val * u_full[dof];
                    }
                }
                if row_free.iter().any(|&(_, v)| v.abs() > 1e-24) {
                    active_rows.push((j, comp, row_free, -g_fixed));
                }
            }
        }

        let nc = active_rows.len();
        let tot = nf + nc;
        for (ci, (_, _, row_free, rhs_c)) in active_rows.iter().enumerate() {
            let l_idx = (nf + ci) as u32;
            for &(fdof, v) in row_free {
                kt.push((fdof as u32, l_idx, v));
                kt.push((l_idx, fdof as u32, v));
            }
            rhs_free.push(*rhs_c);
        }

        let solver = DirectSolver::factor(tot, &kt, false)?;
        let sol = solver.solve(&rhs_free);
        red.scatter(&sol[..nf], &mut u_full);

        let mut lambda_pa = vec![[0.0_f64; 3]; mats.slave_nodes.len()];
        for (ci, &(j, comp, _, _)) in active_rows.iter().enumerate() {
            // Virtual work: delta W_c = lambda · D (du_s - du_m), so sol[nf+ci] is nodal multiplier [Pa]
            lambda_pa[j][comp] = sol[nf + ci];
        }

        let mut max_jump_m = 0.0_f64;
        for g in &self.gps {
            let mut du = [0.0_f64; 3];
            for a in 0..g.slave_n {
                let id = g.slave_nodes[a];
                for c in 0..3 {
                    du[c] += g.ns[a] * u_full[3 * id + c];
                }
            }
            for b in 0..g.master_n {
                let id = g.master_nodes[b];
                for c in 0..3 {
                    du[c] -= g.nm[b] * u_full[3 * id + c];
                }
            }
            max_jump_m = max_jump_m.max(len3(du));
        }

        Ok(MortarTiedSolution3D {
            u: u_full,
            lambda_pa,
            slave_nodes: mats.slave_nodes,
            max_jump_m,
        })
    }
}

/// Extracts outward-oriented `Tri3` boundary faces from a `Tet4` mesh filtered by face centroid predicate.
pub fn extract_tet4_surface_faces(
    nodes: &[[f64; 3]],
    elems: &[[usize; 4]],
    pred: impl Fn([f64; 3]) -> bool,
) -> Vec<ContactFace3d> {
    const TET_FACES: [[usize; 3]; 4] = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]];
    let mut map: std::collections::HashMap<[usize; 3], ([usize; 3], usize)> = std::collections::HashMap::new();
    for el in elems {
        for f in TET_FACES {
            let tri = [el[f[0]], el[f[1]], el[f[2]]];
            let mut key = tri;
            key.sort_unstable();
            map.entry(key)
                .and_modify(|e| e.1 += 1)
                .or_insert((tri, 1));
        }
    }
    let mut out = Vec::new();
    for (_, (tri, count)) in map {
        if count == 1 {
            let c = [
                (nodes[tri[0]][0] + nodes[tri[1]][0] + nodes[tri[2]][0]) / 3.0,
                (nodes[tri[0]][1] + nodes[tri[1]][1] + nodes[tri[2]][1]) / 3.0,
                (nodes[tri[0]][2] + nodes[tri[1]][2] + nodes[tri[2]][2]) / 3.0,
            ];
            if pred(c) {
                out.push(ContactFace3d::Tri(tri));
            }
        }
    }
    out
}

/// Extracts outward-oriented `Quad4` boundary faces from a `Hex8` mesh filtered by face centroid predicate.
pub fn extract_hex8_surface_faces(
    nodes: &[[f64; 3]],
    elems: &[[usize; 8]],
    pred: impl Fn([f64; 3]) -> bool,
) -> Vec<ContactFace3d> {
    const HEX_FACES: [[usize; 4]; 6] = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ];
    let mut map: std::collections::HashMap<[usize; 4], ([usize; 4], usize)> = std::collections::HashMap::new();
    for el in elems {
        for f in HEX_FACES {
            let quad = [el[f[0]], el[f[1]], el[f[2]], el[f[3]]];
            let mut key = quad;
            key.sort_unstable();
            map.entry(key)
                .and_modify(|e| e.1 += 1)
                .or_insert((quad, 1));
        }
    }
    let mut out = Vec::new();
    for (_, (quad, count)) in map {
        if count == 1 {
            let c = [
                0.25 * (nodes[quad[0]][0] + nodes[quad[1]][0] + nodes[quad[2]][0] + nodes[quad[3]][0]),
                0.25 * (nodes[quad[0]][1] + nodes[quad[1]][1] + nodes[quad[2]][1] + nodes[quad[3]][1]),
                0.25 * (nodes[quad[0]][2] + nodes[quad[1]][2] + nodes[quad[2]][2] + nodes[quad[3]][2]),
            ];
            if pred(c) {
                out.push(ContactFace3d::Quad(quad));
            }
        }
    }
    out
}
