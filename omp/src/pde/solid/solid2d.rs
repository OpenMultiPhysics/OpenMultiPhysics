//! Global assembly and linear solves for 2D solids (plane stress / strain) and 2D scalar conduction.
//!
//! DOF numbering: node i → (2i, 2i + 1) = (u_x, u_y) for [`Solid2d`], node i → i for [`Conduction2d`].
//! Units: lengths m, thickness m, forces N, stresses Pa.

use super::elem2d::{self, Gp};
use super::mat::D2;
use super::mesh2d::{Edge, ElemKind, Mesh2d};
use crate::pde::direct::{Csr, DirectSolver, Reduction};

/// Triplet list (row, column, value) with duplicates to be summed.
pub type Trips = Vec<(u32, u32, f64)>;

/// A 2D linear elastic solid: mesh, constitutive matrix per material id, thickness.
#[derive(Clone, Debug)]
pub struct Solid2d {
    pub mesh: Mesh2d,
    /// constitutive matrix per material id (Pa)
    pub d: Vec<D2>,
    /// density per material id (kg/m³)
    pub rho: Vec<f64>,
    /// out-of-plane thickness (m); 1 for plane strain per unit depth
    pub thickness: f64,
    /// Gauss points per direction
    pub order: usize,
}

fn default_order(kind: ElemKind) -> usize {
    match kind {
        ElemKind::Q4 => 2,
        ElemKind::Q8 => 3,
    }
}

impl Solid2d {
    pub fn new(mesh: Mesh2d, d: Vec<D2>, thickness: f64) -> Solid2d {
        let order = default_order(mesh.kind);
        let nm = d.len();
        Solid2d { mesh, d, rho: vec![0.0; nm], thickness, order }
    }

    pub fn ndof(&self) -> usize {
        2 * self.mesh.nodes.len()
    }

    fn dofs(&self, e: usize) -> Vec<usize> {
        self.mesh.elems[e].iter().flat_map(|&n| [2 * n, 2 * n + 1]).collect()
    }

    /// Element displacement vector.
    pub fn elem_u(&self, e: usize, u: &[f64]) -> Vec<f64> {
        self.dofs(e).iter().map(|&k| u[k]).collect()
    }

    /// Global stiffness (triplets).
    pub fn stiffness(&self) -> Trips {
        let mut t = Vec::new();
        for e in 0..self.mesh.elems.len() {
            let c = self.mesh.elem_coords(e);
            let ke = elem2d::stiffness(self.mesh.kind, &c, &self.d[self.mesh.mat[e]], self.thickness, self.order);
            push_elem(&mut t, &self.dofs(e), &ke);
        }
        t
    }

    /// Global consistent mass (triplets).
    pub fn mass(&self) -> Trips {
        let mut t = Vec::new();
        for e in 0..self.mesh.elems.len() {
            let c = self.mesh.elem_coords(e);
            let me = elem2d::mass(self.mesh.kind, &c, self.rho[self.mesh.mat[e]], self.thickness, self.order);
            push_elem(&mut t, &self.dofs(e), &me);
        }
        t
    }

    /// Consistent nodal forces of a traction `tr(x, n)` (Pa, n = outward unit normal) on boundary edges.
    pub fn edge_load(&self, edges: &[Edge], tr: &dyn Fn([f64; 2], [f64; 2]) -> [f64; 2]) -> Vec<f64> {
        let mut f = vec![0.0f64; self.ndof()];
        let (sp, sw) = elem2d::gauss_1d(4);
        for ed in edges {
            let k = ed.nodes.len();
            let xs: Vec<[f64; 2]> = ed.nodes.iter().map(|&n| self.mesh.nodes[n]).collect();
            for (&s, &w) in sp.iter().zip(&sw) {
                let (n, dn) = elem2d::edge_shape(k, s);
                let mut x = [0.0f64; 2];
                let mut dx = [0.0f64; 2];
                for a in 0..k {
                    for r in 0..2 {
                        x[r] += n[a] * xs[a][r];
                        dx[r] += dn[a] * xs[a][r];
                    }
                }
                let len = dx[0].hypot(dx[1]);
                if len <= 0.0 {
                    continue;
                }
                let nrm = [dx[1] / len, -dx[0] / len];
                let tv = tr(x, nrm);
                for a in 0..k {
                    let node = ed.nodes[a];
                    f[2 * node] += n[a] * tv[0] * len * w * self.thickness;
                    f[2 * node + 1] += n[a] * tv[1] * len * w * self.thickness;
                }
            }
        }
        f
    }

    /// Stresses at the Gauss points of each element: (position, [σxx, σyy, τxy]).
    pub fn gauss_stress(&self, u: &[f64]) -> Vec<Vec<([f64; 2], [f64; 3])>> {
        let nn = self.mesh.kind.n_nodes();
        (0..self.mesh.elems.len())
            .map(|e| {
                let c = self.mesh.elem_coords(e);
                let ue = self.elem_u(e, u);
                let d = &self.d[self.mesh.mat[e]];
                elem2d::gauss_points(self.mesh.kind, &c, self.order)
                    .iter()
                    .map(|g| (g.x, elem2d::stress(d, &elem2d::strain(g, nn, &ue))))
                    .collect()
            })
            .collect()
    }

    /// Nodal stresses: direct evaluation at each element's nodes, averaged over the elements sharing
    /// a node (singular collapsed corners are skipped).
    pub fn nodal_stress(&self, u: &[f64]) -> Vec<[f64; 3]> {
        let nn = self.mesh.kind.n_nodes();
        let mut acc = vec![[0.0f64; 3]; self.mesh.nodes.len()];
        let mut cnt = vec![0usize; self.mesh.nodes.len()];
        for e in 0..self.mesh.elems.len() {
            let c = self.mesh.elem_coords(e);
            let ue = self.elem_u(e, u);
            let d = &self.d[self.mesh.mat[e]];
            for a in 0..nn {
                let xi = elem2d::node_natural(a);
                if let Some(g) = elem2d::eval(self.mesh.kind, &c, xi[0], xi[1]) {
                    let s = elem2d::stress(d, &elem2d::strain(&g, nn, &ue));
                    let n = self.mesh.elems[e][a];
                    for r in 0..3 {
                        acc[n][r] += s[r];
                    }
                    cnt[n] += 1;
                }
            }
        }
        for (a, &c) in acc.iter_mut().zip(&cnt) {
            if c > 0 {
                for v in a.iter_mut() {
                    *v /= c as f64;
                }
            }
        }
        acc
    }

    /// Strain energy ½ uᵀ K u (J, with thickness).
    pub fn strain_energy(&self, u: &[f64]) -> f64 {
        let k = Csr::from_triplets(self.ndof(), &self.stiffness());
        let ku = k.mul(u);
        0.5 * u.iter().zip(&ku).map(|(a, b)| a * b).sum::<f64>()
    }

    /// Gauss data of element `e` (for post-processing such as domain integrals).
    pub fn elem_gauss(&self, e: usize) -> Vec<Gp> {
        elem2d::gauss_points(self.mesh.kind, &self.mesh.elem_coords(e), self.order)
    }
}

/// Scalar conduction on a 2D mesh (heat: k in W/(m·K), T in K; electric: σ in S/m, φ in V).
#[derive(Clone, Debug)]
pub struct Conduction2d {
    pub mesh: Mesh2d,
    /// conductivity tensor per material id
    pub k: Vec<[[f64; 2]; 2]>,
    pub thickness: f64,
    pub order: usize,
}

impl Conduction2d {
    pub fn new(mesh: Mesh2d, k_iso: &[f64], thickness: f64) -> Conduction2d {
        let order = default_order(mesh.kind);
        Conduction2d { mesh, k: k_iso.iter().map(|&k| [[k, 0.0], [0.0, k]]).collect(), thickness, order }
    }

    pub fn matrix(&self) -> Trips {
        let mut t = Vec::new();
        for e in 0..self.mesh.elems.len() {
            let c = self.mesh.elem_coords(e);
            let ke = elem2d::conduction(self.mesh.kind, &c, &self.k[self.mesh.mat[e]], self.thickness, self.order);
            push_elem(&mut t, &self.mesh.elems[e], &ke);
        }
        t
    }
}

/// Adds a dense element matrix (row-major, size dofs.len()²).
pub fn push_elem(t: &mut Trips, dofs: &[usize], ke: &[f64]) {
    let nd = dofs.len();
    for i in 0..nd {
        for j in 0..nd {
            let v = ke[i * nd + j];
            if v != 0.0 {
                t.push((dofs[i] as u32, dofs[j] as u32, v));
            }
        }
    }
}

/// Solves K u = f with prescribed values `fixed` (dof, value). `spd`: try Cholesky first.
pub fn solve_dirichlet(n: usize, k: &[(u32, u32, f64)], f: &[f64], fixed: &[(usize, f64)], spd: bool) -> Result<Vec<f64>, String> {
    let mut is_fixed = vec![false; n];
    let mut u = vec![0.0f64; n];
    for &(d, v) in fixed {
        is_fixed[d] = true;
        u[d] = v;
    }
    let red = Reduction::new(&is_fixed);
    let kr = red.restrict(k);
    let rhs = red.lifted_rhs(k, f, &u);
    let solver = DirectSolver::factor(red.n_free(), &kr, spd)?;
    let x = solver.solve(&rhs);
    if x.iter().any(|v| !v.is_finite()) {
        return Err("linear solve failed (singular stiffness: missing supports?)".into());
    }
    red.scatter(&x, &mut u);
    Ok(u)
}

/// Residual K u − f (reaction forces at the constrained DOFs).
pub fn residual(n: usize, k: &[(u32, u32, f64)], u: &[f64], f: &[f64]) -> Vec<f64> {
    let kc = Csr::from_triplets(n, k);
    let ku = kc.mul(u);
    ku.iter().zip(f).map(|(a, b)| a - b).collect()
}

/// Fixed-DOF list setting both components of `nodes` (`which` = Some(0|1) for one component).
pub fn fix_nodes(nodes: &[usize], which: Option<usize>, value: f64) -> Vec<(usize, f64)> {
    let mut out = Vec::new();
    for &n in nodes {
        match which {
            Some(c) => out.push((2 * n + c, value)),
            None => {
                out.push((2 * n, value));
                out.push((2 * n + 1, value));
            }
        }
    }
    out
}
