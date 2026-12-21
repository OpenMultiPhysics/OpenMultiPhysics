//! Global assembly and linear solves for 2D solids (plane stress / strain) and 2D scalar conduction.
//!
//! DOF numbering: node i → (2i, 2i + 1) = (u_x, u_y) for [`Solid2d`], node i → i for [`Conduction2d`].
//! Units: lengths m, thickness m, forces N, stresses Pa.

use rayon::prelude::*;

use super::elem2d::{self, Gp};
use super::mat::D2;
use super::mesh2d::{Edge, ElemKind, Mesh2d};
use crate::pde::direct::{Csr, DirectSolver, Reduction};

/// Minimum element count to parallelize 2D FEA triplet assembly across Rayon threads.
const PAR_ELEM_MIN: usize = 256;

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

    #[inline]
    fn elem_dofs(&self, e: usize) -> ([usize; 16], usize) {
        let mut buf = [0usize; 16];
        let nodes = &self.mesh.elems[e];
        debug_assert!(nodes.len() <= 8);
        for (k, &n) in nodes.iter().enumerate() {
            buf[2 * k] = 2 * n;
            buf[2 * k + 1] = 2 * n + 1;
        }
        (buf, 2 * nodes.len())
    }

    #[inline]
    fn elem_u_stack(&self, e: usize, u: &[f64]) -> ([f64; 16], usize) {
        let (dofs, nd) = self.elem_dofs(e);
        let mut buf = [0.0f64; 16];
        for k in 0..nd {
            buf[k] = u[dofs[k]];
        }
        (buf, nd)
    }

    /// Element displacement vector.
    pub fn elem_u(&self, e: usize, u: &[f64]) -> Vec<f64> {
        let (buf, nd) = self.elem_u_stack(e, u);
        buf[..nd].to_vec()
    }

    fn stiffness_serial(&self) -> Trips {
        let ne = self.mesh.elems.len();
        let nd_est = 2 * self.mesh.kind.n_nodes();
        let mut t = Vec::with_capacity(ne * nd_est * nd_est);
        for e in 0..ne {
            let c = self.mesh.elem_coords(e);
            let ke = elem2d::stiffness(self.mesh.kind, &c, &self.d[self.mesh.mat[e]], self.thickness, self.order);
            let (dofs, nd) = self.elem_dofs(e);
            push_elem(&mut t, &dofs[..nd], &ke);
        }
        t
    }

    /// Global stiffness (triplets).
    pub fn stiffness(&self) -> Trips {
        let ne = self.mesh.elems.len();
        if ne < PAR_ELEM_MIN {
            return self.stiffness_serial();
        }
        let nd_est = 2 * self.mesh.kind.n_nodes();
        let chunk_sz = (ne / (rayon::current_num_threads() * 4).max(1)).max(32);
        let n_chunks = ne.div_ceil(chunk_sz);
        let chunks: Vec<Trips> = (0..n_chunks)
            .into_par_iter()
            .map(|ci| {
                let e0 = ci * chunk_sz;
                let e1 = (e0 + chunk_sz).min(ne);
                let mut local = Vec::with_capacity((e1 - e0) * nd_est * nd_est);
                for e in e0..e1 {
                    let c = self.mesh.elem_coords(e);
                    let ke =
                        elem2d::stiffness(self.mesh.kind, &c, &self.d[self.mesh.mat[e]], self.thickness, self.order);
                    let (dofs, nd) = self.elem_dofs(e);
                    push_elem(&mut local, &dofs[..nd], &ke);
                }
                local
            })
            .collect();
        let total: usize = chunks.iter().map(Vec::len).sum();
        let mut t = Vec::with_capacity(total);
        for c in chunks {
            t.extend_from_slice(&c);
        }
        t
    }

    fn mass_serial(&self) -> Trips {
        let ne = self.mesh.elems.len();
        let nd_est = 2 * self.mesh.kind.n_nodes();
        let mut t = Vec::with_capacity(ne * nd_est * nd_est);
        for e in 0..ne {
            let c = self.mesh.elem_coords(e);
            let me = elem2d::mass(self.mesh.kind, &c, self.rho[self.mesh.mat[e]], self.thickness, self.order);
            let (dofs, nd) = self.elem_dofs(e);
            push_elem(&mut t, &dofs[..nd], &me);
        }
        t
    }

    /// Global consistent mass (triplets).
    pub fn mass(&self) -> Trips {
        let ne = self.mesh.elems.len();
        if ne < PAR_ELEM_MIN {
            return self.mass_serial();
        }
        let nd_est = 2 * self.mesh.kind.n_nodes();
        let chunk_sz = (ne / (rayon::current_num_threads() * 4).max(1)).max(32);
        let n_chunks = ne.div_ceil(chunk_sz);
        let chunks: Vec<Trips> = (0..n_chunks)
            .into_par_iter()
            .map(|ci| {
                let e0 = ci * chunk_sz;
                let e1 = (e0 + chunk_sz).min(ne);
                let mut local = Vec::with_capacity((e1 - e0) * nd_est * nd_est);
                for e in e0..e1 {
                    let c = self.mesh.elem_coords(e);
                    let me = elem2d::mass(self.mesh.kind, &c, self.rho[self.mesh.mat[e]], self.thickness, self.order);
                    let (dofs, nd) = self.elem_dofs(e);
                    push_elem(&mut local, &dofs[..nd], &me);
                }
                local
            })
            .collect();
        let total: usize = chunks.iter().map(Vec::len).sum();
        let mut t = Vec::with_capacity(total);
        for c in chunks {
            t.extend_from_slice(&c);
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
                let (ue, nd) = self.elem_u_stack(e, u);
                let d = &self.d[self.mesh.mat[e]];
                elem2d::gauss_points(self.mesh.kind, &c, self.order)
                    .iter()
                    .map(|g| (g.x, elem2d::stress(d, &elem2d::strain(g, nn, &ue[..nd]))))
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
            let (ue, nd) = self.elem_u_stack(e, u);
            let d = &self.d[self.mesh.mat[e]];
            for a in 0..nn {
                let xi = elem2d::node_natural(a);
                if let Some(g) = elem2d::eval(self.mesh.kind, &c, xi[0], xi[1]) {
                    let s = elem2d::stress(d, &elem2d::strain(&g, nn, &ue[..nd]));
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

    /// Equivalent nodal thermal force vector $\mathbf{f}_{\text{th}} = \sum_e \int_{\Omega_e} \mathbf{B}^T \mathbf{D} \boldsymbol{\varepsilon}_{\text{th}} t \, d\Omega$ [N]
    /// for a uniform initial thermal strain `eps_th = [ε_th_xx, ε_th_yy, γ_th_xy]`.
    pub fn thermal_load(&self, eps_th: [f64; 3]) -> Vec<f64> {
        let mut f = vec![0.0f64; self.ndof()];
        if eps_th[0] == 0.0 && eps_th[1] == 0.0 && eps_th[2] == 0.0 {
            return f;
        }
        let nn = self.mesh.kind.n_nodes();
        for e in 0..self.mesh.elems.len() {
            let c = self.mesh.elem_coords(e);
            let s_th = elem2d::stress(&self.d[self.mesh.mat[e]], &eps_th);
            for g in elem2d::gauss_points(self.mesh.kind, &c, self.order) {
                let wt = g.w * self.thickness;
                for a in 0..nn {
                    let node = self.mesh.elems[e][a];
                    f[2 * node] += (g.dndx[a][0] * s_th[0] + g.dndx[a][1] * s_th[2]) * wt;
                    f[2 * node + 1] += (g.dndx[a][1] * s_th[1] + g.dndx[a][0] * s_th[2]) * wt;
                }
            }
        }
        f
    }

    /// Equivalent nodal thermal force vector
    /// $\mathbf{f}_{\text{th}} = \sum_e \int_{\Omega_e} \mathbf{B}^T \mathbf{D} \boldsymbol{\varepsilon}_{\text{th}}(\mathbf{x})\, t\, d\Omega$ [N]
    /// for a spatially varying nodal temperature change field `nodal_delta_t` [K] and isotropic
    /// thermal expansion coefficient `alpha` [1/K].
    ///
    /// Automatically detects plane stress vs. plane strain from the element constitutive matrix
    /// `self.d[mat]` compared against `(e, nu)`:
    /// - Plane stress: $\boldsymbol{\varepsilon}_{\text{th}} = \alpha \Delta T(\mathbf{x})\,[1, 1, 0]^T$
    /// - Plane strain: $\boldsymbol{\varepsilon}_{\text{th}}^{\text{eff}} = (1 + \nu)\alpha \Delta T(\mathbf{x})\,[1, 1, 0]^T$
    ///   (capturing the $\sigma_{zz} = -E\alpha\Delta T$ out-of-plane constraint so $\sigma_{xx}, \sigma_{yy}$
    ///   receive $-E\alpha\Delta T / (1 - 2\nu)$).
    pub fn thermal_load_nodal(&self, e: f64, nu: f64, alpha: f64, nodal_delta_t: &[f64]) -> Vec<f64> {
        let mut f = vec![0.0f64; self.ndof()];
        if alpha == 0.0 || nodal_delta_t.is_empty() {
            return f;
        }
        debug_assert_eq!(nodal_delta_t.len(), self.mesh.nodes.len());
        let d_stress_00 = e / (1.0 - nu * nu);
        let d_strain_00 = e * (1.0 - nu) / ((1.0 + nu) * (1.0 - 2.0 * nu));
        let nn = self.mesh.kind.n_nodes();
        for el in 0..self.mesh.elems.len() {
            let d = &self.d[self.mesh.mat[el]];
            let is_plane_strain =
                nu.abs() > 1e-12 && (d[0][0] - d_strain_00).abs() < (d[0][0] - d_stress_00).abs();
            let alpha_eff = if is_plane_strain { alpha * (1.0 + nu) } else { alpha };
            let c = self.mesh.elem_coords(el);
            let s_unit = elem2d::stress(d, &[alpha_eff, alpha_eff, 0.0]);
            for g in elem2d::gauss_points(self.mesh.kind, &c, self.order) {
                let mut dt_q = 0.0;
                for a in 0..nn {
                    dt_q += g.n[a] * nodal_delta_t[self.mesh.elems[el][a]];
                }
                let wt = g.w * self.thickness * dt_q;
                let s0 = s_unit[0] * wt;
                let s1 = s_unit[1] * wt;
                let s2 = s_unit[2] * wt;
                for a in 0..nn {
                    let node = self.mesh.elems[el][a];
                    f[2 * node] += g.dndx[a][0] * s0 + g.dndx[a][1] * s2;
                    f[2 * node + 1] += g.dndx[a][1] * s1 + g.dndx[a][0] * s2;
                }
            }
        }
        f
    }

    /// Nodal stresses $\boldsymbol{\sigma} = \mathbf{D}(\boldsymbol{\varepsilon}(\mathbf{u}) - \boldsymbol{\varepsilon}_{\text{th}})$
    /// averaged over the elements sharing each node (reduces to [`Solid2d::nodal_stress`] when `eps_th == [0; 3]`).
    pub fn nodal_stress_thermal(&self, u: &[f64], eps_th: [f64; 3]) -> Vec<[f64; 3]> {
        if eps_th[0] == 0.0 && eps_th[1] == 0.0 && eps_th[2] == 0.0 {
            return self.nodal_stress(u);
        }
        let nn = self.mesh.kind.n_nodes();
        let mut acc = vec![[0.0f64; 3]; self.mesh.nodes.len()];
        let mut cnt = vec![0usize; self.mesh.nodes.len()];
        for e in 0..self.mesh.elems.len() {
            let c = self.mesh.elem_coords(e);
            let (ue, nd) = self.elem_u_stack(e, u);
            let d = &self.d[self.mesh.mat[e]];
            for a in 0..nn {
                let xi = elem2d::node_natural(a);
                if let Some(g) = elem2d::eval(self.mesh.kind, &c, xi[0], xi[1]) {
                    let mut ep = elem2d::strain(&g, nn, &ue[..nd]);
                    for r in 0..3 {
                        ep[r] -= eps_th[r];
                    }
                    let s = elem2d::stress(d, &ep);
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

    /// Elastic strain energy $\frac{1}{2} \int (\boldsymbol{\varepsilon} - \boldsymbol{\varepsilon}_{\text{th}})^T \mathbf{D} (\boldsymbol{\varepsilon} - \boldsymbol{\varepsilon}_{\text{th}}) t \, d\Omega$ [J].
    pub fn strain_energy_thermal(&self, u: &[f64], eps_th: [f64; 3]) -> f64 {
        if eps_th[0] == 0.0 && eps_th[1] == 0.0 && eps_th[2] == 0.0 {
            return self.strain_energy(u);
        }
        let nn = self.mesh.kind.n_nodes();
        let mut e_tot = 0.0f64;
        for e in 0..self.mesh.elems.len() {
            let c = self.mesh.elem_coords(e);
            let (ue, nd) = self.elem_u_stack(e, u);
            let d = &self.d[self.mesh.mat[e]];
            for g in elem2d::gauss_points(self.mesh.kind, &c, self.order) {
                let mut ep = elem2d::strain(&g, nn, &ue[..nd]);
                for r in 0..3 {
                    ep[r] -= eps_th[r];
                }
                let s = elem2d::stress(d, &ep);
                e_tot += 0.5 * (ep[0] * s[0] + ep[1] * s[1] + ep[2] * s[2]) * g.w * self.thickness;
            }
        }
        e_tot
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

    fn matrix_serial(&self) -> Trips {
        let ne = self.mesh.elems.len();
        let nn = self.mesh.kind.n_nodes();
        let mut t = Vec::with_capacity(ne * nn * nn);
        for e in 0..ne {
            let c = self.mesh.elem_coords(e);
            let ke = elem2d::conduction(self.mesh.kind, &c, &self.k[self.mesh.mat[e]], self.thickness, self.order);
            push_elem(&mut t, &self.mesh.elems[e], &ke);
        }
        t
    }

    pub fn matrix(&self) -> Trips {
        let ne = self.mesh.elems.len();
        if ne < PAR_ELEM_MIN {
            return self.matrix_serial();
        }
        let nn = self.mesh.kind.n_nodes();
        let chunk_sz = (ne / (rayon::current_num_threads() * 4).max(1)).max(32);
        let n_chunks = ne.div_ceil(chunk_sz);
        let chunks: Vec<Trips> = (0..n_chunks)
            .into_par_iter()
            .map(|ci| {
                let e0 = ci * chunk_sz;
                let e1 = (e0 + chunk_sz).min(ne);
                let mut local = Vec::with_capacity((e1 - e0) * nn * nn);
                for e in e0..e1 {
                    let c = self.mesh.elem_coords(e);
                    let ke =
                        elem2d::conduction(self.mesh.kind, &c, &self.k[self.mesh.mat[e]], self.thickness, self.order);
                    push_elem(&mut local, &self.mesh.elems[e], &ke);
                }
                local
            })
            .collect();
        let total: usize = chunks.iter().map(Vec::len).sum();
        let mut t = Vec::with_capacity(total);
        for c in chunks {
            t.extend_from_slice(&c);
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
pub fn solve_dirichlet(
    n: usize,
    k: &[(u32, u32, f64)],
    f: &[f64],
    fixed: &[(usize, f64)],
    spd: bool,
) -> Result<Vec<f64>, String> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pde::solid::mat::{PlaneKind, iso_plane};
    use crate::pde::solid::mesh2d::{graded, uniform};

    #[test]
    fn parallel_assembly_matches_serial_bit_for_bit() {
        for &kind in &[ElemKind::Q4, ElemKind::Q8] {
            let xs = graded(0.0, 2.0, 20, 1.05);
            let ys = uniform(0.0, 1.0, 16);
            let mut mesh = Mesh2d::tensor(&xs, &ys, kind);
            assert!(mesh.elems.len() >= PAR_ELEM_MIN);
            for (e, m) in mesh.mat.iter_mut().enumerate() {
                *m = e % 2;
            }
            let d = vec![iso_plane(210e9, 0.3, PlaneKind::Stress), iso_plane(70e9, 0.33, PlaneKind::Strain)];
            let mut solid = Solid2d::new(mesh.clone(), d, 0.02);
            solid.rho = vec![7850.0, 2700.0];

            let k_par = solid.stiffness();
            let k_ser = solid.stiffness_serial();
            assert_eq!(k_par, k_ser, "stiffness mismatch for {kind:?}");

            let m_par = solid.mass();
            let m_ser = solid.mass_serial();
            assert_eq!(m_par, m_ser, "mass mismatch for {kind:?}");

            let cond = Conduction2d::new(mesh, &[45.0, 205.0], 0.02);
            let c_par = cond.matrix();
            let c_ser = cond.matrix_serial();
            assert_eq!(c_par, c_ser, "conduction mismatch for {kind:?}");
        }
    }
}
