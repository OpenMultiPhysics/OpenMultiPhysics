//! Layer-by-layer element-birth inherent-strain thermomechanical solver for LPBF additive manufacturing.
//!
//! Uses `omp::pde::direct::{DirectSolver, Reduction}` (`faer` sparse Cholesky/LU) and
//! `omp::pde::solid::{Mesh2d, ElemKind, elem2d, mat}`.
//!
//! Formulation (Keller & Ploshikhin 2014; Liang et al. 2018):
//! * Incremental layer-by-layer element activation: for build layer $k$, only elements in layers
//!   $1 \dots k$ participate in the global stiffness $\mathbf{K}_k$. Newly activated elements receive
//!   their anisotropic inherent plastic strain $\boldsymbol{\varepsilon}^*_k$, yielding nodal load
//!   $\mathbf{f}_k = \int_{\Omega_{\text{layer},k}} \mathbf{B}^T \mathbf{D} \boldsymbol{\varepsilon}^*_k\,\mathrm{d}\Omega$.
//! * Support removal (springback): releasing sacrificial support constraints applies the negated support
//!   reaction forces $-\mathbf{R}_{\text{supp}}$ on the post-cut active mesh stiffness.
//! * Geometric pre-distortion compensation: fixed-point shape update
//!   $\mathbf{x}_{\text{comp}}^{(m+1)} = \mathbf{x}_{\text{comp}}^{(m)} - \alpha (\mathbf{x}_{\text{comp}}^{(m)} + \mathbf{u}_{\text{distort}} - \mathbf{x}_{\text{nom}})$.

use crate::pde::direct::{DirectSolver, Reduction};
use crate::pde::solid::elem2d;
use crate::pde::solid::mat::{self, C6, D2, PlaneKind};
use crate::pde::solid::mesh2d::{ElemKind, Mesh2d};

/// Reusable sparse direct factorizations across layers and pre-distortion compensation iterations.
#[derive(Default)]
struct LpbfSolverCache {
    build_solver: Option<DirectSolver>,
    release_solver: Option<DirectSolver>,
}

/// Precomputed CSC-ordered deduplicated triplet buffer with O(1) element-to-slot scatter maps
/// and per-free-DOF diagonal slots so layer-by-layer element birth keeps a fixed sparsity pattern
/// for [`DirectSolver::refactor_values`].
struct FixedPattern {
    trips: Vec<(u32, u32, f64)>,
    elem_slots: Vec<u32>,
    elem_offsets: Vec<usize>,
    diag_slots: Vec<u32>,
}

impl FixedPattern {
    fn build<F>(ne: usize, elem_dofs: F, red: &Reduction) -> Self
    where
        F: Fn(usize) -> Vec<usize>,
    {
        let n_free = red.n_free();
        let mut col_rows: Vec<Vec<u32>> = vec![Vec::new(); n_free];
        for r in 0..n_free {
            col_rows[r].push(r as u32);
        }
        let mut cached_dofs: Vec<Vec<usize>> = Vec::with_capacity(ne);
        let mut total_slots = 0usize;
        for e in 0..ne {
            let dofs = elem_dofs(e);
            total_slots += dofs.len() * dofs.len();
            let mut free_d = Vec::with_capacity(dofs.len());
            for &g in &dofs {
                let r = red.map[g];
                if r != u32::MAX {
                    free_d.push(r);
                }
            }
            for &rb in &free_d {
                col_rows[rb as usize].extend_from_slice(&free_d);
            }
            cached_dofs.push(dofs);
        }
        let mut col_ptr = Vec::with_capacity(n_free + 1);
        col_ptr.push(0usize);
        let mut nnz = 0usize;
        for col in &mut col_rows {
            col.sort_unstable();
            col.dedup();
            nnz += col.len();
            col_ptr.push(nnz);
        }
        let mut trips = Vec::with_capacity(nnz);
        for (c, rows) in col_rows.iter().enumerate() {
            let cu = c as u32;
            for &r in rows {
                trips.push((r, cu, 0.0));
            }
        }
        let slot_of = |r: u32, c: u32| -> u32 {
            let cu = c as usize;
            let pos = col_rows[cu].binary_search(&r).expect("LPBF pattern entry present");
            (col_ptr[cu] + pos) as u32
        };
        let mut diag_slots = Vec::with_capacity(n_free);
        for r in 0..n_free {
            let ru = r as u32;
            diag_slots.push(slot_of(ru, ru));
        }
        let mut elem_offsets = Vec::with_capacity(ne + 1);
        let mut elem_slots = Vec::with_capacity(total_slots);
        elem_offsets.push(0);
        for dofs in &cached_dofs {
            for &ga in dofs {
                let ra = red.map[ga];
                for &gb in dofs {
                    let rb = red.map[gb];
                    let slot = if ra != u32::MAX && rb != u32::MAX { slot_of(ra, rb) } else { u32::MAX };
                    elem_slots.push(slot);
                }
            }
            elem_offsets.push(elem_slots.len());
        }
        Self { trips, elem_slots, elem_offsets, diag_slots }
    }

    #[inline]
    fn clear_values(&mut self) {
        for entry in &mut self.trips {
            entry.2 = 0.0;
        }
    }

    #[inline]
    fn scatter_elem(&mut self, e: usize, ke: &[f64]) {
        let slots = &self.elem_slots[self.elem_offsets[e]..self.elem_offsets[e + 1]];
        for (idx, &slot) in slots.iter().enumerate() {
            if slot != u32::MAX {
                self.trips[slot as usize].2 += ke[idx];
            }
        }
    }
}

/// Anisotropic inherent plastic strain vector [xx, yy, zz] [-].
#[derive(Clone, Copy, Debug, Default)]
pub struct InherentStrain {
    pub eps_xx: f64,
    pub eps_yy: f64,
    pub eps_zz: f64,
}

impl InherentStrain {
    pub fn new(eps_xx: f64, eps_yy: f64, eps_zz: f64) -> Self {
        Self { eps_xx, eps_yy, eps_zz }
    }
}

/// Elastic and thermal-mechanical properties of an LPBF alloy.
#[derive(Clone, Debug)]
pub struct LpbfMaterial {
    pub name: String,
    pub young_pa: f64,
    pub poisson: f64,
    pub yield_pa: f64,
    pub alpha_cte: f64,
}

impl LpbfMaterial {
    pub fn ti6al4v() -> Self {
        Self { name: "Ti-6Al-4V".into(), young_pa: 114.0e9, poisson: 0.34, yield_pa: 950.0e6, alpha_cte: 9.0e-6 }
    }

    pub fn inconel_718() -> Self {
        Self { name: "Inconel 718".into(), young_pa: 200.0e9, poisson: 0.29, yield_pa: 1030.0e6, alpha_cte: 13.0e-6 }
    }

    pub fn stainless_316l() -> Self {
        Self {
            name: "316L Stainless Steel".into(),
            young_pa: 193.0e9,
            poisson: 0.30,
            yield_pa: 450.0e6,
            alpha_cte: 16.0e-6,
        }
    }

    pub fn alsi10mg() -> Self {
        Self { name: "AlSi10Mg".into(), young_pa: 70.0e9, poisson: 0.33, yield_pa: 240.0e6, alpha_cte: 21.0e-6 }
    }
}

/// Convergence record of one pre-distortion compensation iteration.
#[derive(Clone, Copy, Debug)]
pub struct CompensationStep {
    pub iter: usize,
    pub max_error_m: f64,
    pub rms_error_m: f64,
}

/// Layer-by-layer recoater-blade interference diagnostic during LPBF build.
///
/// Tracks upward out-of-plane curl (`+y` in 2D, `+z` in 3D) of active nodes after
/// each solidified layer step relative to the nominal powder-layer thickness `t_layer`.
/// Recoater collision risk is flagged when upward protrusion approaches or exceeds
/// `layer_thickness_m`.
#[derive(Clone, Debug, Default)]
pub struct RecoaterClearanceReport {
    pub layer_thickness_m: f64,
    pub max_upward_protrusion_m: f64,
    pub min_clearance_m: f64,
    pub interference_ratio: f64,
    pub collision_risk: bool,
    pub critical_layer: usize,
    pub layer_max_upward_m: Vec<f64>,
}

impl RecoaterClearanceReport {
    fn from_layer_peaks(layer_thickness_m: f64, layer_max_upward_m: Vec<f64>) -> Self {
        let mut max_up = 0.0_f64;
        let mut crit_layer = 0usize;
        for (l, &u) in layer_max_upward_m.iter().enumerate() {
            if u > max_up {
                max_up = u;
                crit_layer = l;
            }
        }
        let min_clearance_m = layer_thickness_m - max_up;
        let interference_ratio = if layer_thickness_m > 0.0 { max_up / layer_thickness_m } else { 0.0 };
        Self {
            layer_thickness_m,
            max_upward_protrusion_m: max_up,
            min_clearance_m,
            interference_ratio,
            collision_risk: layer_thickness_m > 0.0 && max_up >= layer_thickness_m,
            critical_layer: crit_layer,
            layer_max_upward_m,
        }
    }
}

/// Output of a 2D inherent-strain LPBF build + support-release simulation.
#[derive(Clone, Debug)]
pub struct Lpbf2dResult {
    /// Nodal displacements before sacrificial support removal [m] (2*n_nodes).
    pub u_build: Vec<f64>,
    /// Nodal displacements after sacrificial support removal [m] (2*n_nodes).
    pub u_released: Vec<f64>,
    /// Element-averaged residual Cauchy stress [sigma_xx, sigma_yy, tau_xy] [Pa].
    pub stress_elem: Vec<[f64; 3]>,
    /// Element-averaged von Mises residual stress [Pa].
    pub von_mises_elem: Vec<f64>,
    /// Maximum displacement magnitude after support release [m].
    pub max_displacement_m: f64,
}

/// 2D Q4/Q8 layer-by-layer element-birth inherent-strain FEM solver.
#[derive(Clone, Debug)]
pub struct Lpbf2dSolver {
    pub mesh: Mesh2d,
    pub mat: LpbfMaterial,
    pub plane: PlaneKind,
    pub thickness: f64,
    /// Build layer index per element (`0..n_layers`).
    pub elem_layer: Vec<usize>,
    /// Inherent strain assigned to each element.
    pub elem_strain: Vec<InherentStrain>,
    /// Whether an element is sacrificial support material (removed or decoupled at release).
    pub is_support: Vec<bool>,
    /// Base plate DOFs kept permanently fixed (2*n_nodes).
    pub base_fixed: Vec<bool>,
    /// Temporary support DOFs fixed during build and released after build (2*n_nodes).
    pub support_fixed: Vec<bool>,
}

impl Lpbf2dSolver {
    /// Constructs a 2D solver from a mesh where all elements belong to given layers.
    pub fn new(
        mesh: Mesh2d,
        mat: LpbfMaterial,
        plane: PlaneKind,
        thickness: f64,
        elem_layer: Vec<usize>,
        elem_strain: Vec<InherentStrain>,
    ) -> Self {
        let ne = mesh.elems.len();
        let ndof = 2 * mesh.nodes.len();
        Self {
            mesh,
            mat,
            plane,
            thickness,
            elem_layer,
            elem_strain,
            is_support: vec![false; ne],
            base_fixed: vec![false; ndof],
            support_fixed: vec![false; ndof],
        }
    }

    fn d_mat(&self) -> D2 {
        mat::iso_plane(self.mat.young_pa, self.mat.poisson, self.plane)
    }

    fn order(&self) -> usize {
        match self.mesh.kind {
            ElemKind::Q4 => 2,
            ElemKind::Q8 => 3,
        }
    }

    fn elem_dofs(&self, e: usize) -> Vec<usize> {
        self.mesh.elems[e].iter().flat_map(|&n| [2 * n, 2 * n + 1]).collect()
    }

    fn elem_inherent_load(&self, e: usize, d: &D2) -> Vec<f64> {
        let nn = self.mesh.kind.n_nodes();
        let nd = 2 * nn;
        let mut fe = vec![0.0; nd];
        let c = self.mesh.elem_coords(e);
        let es = self.elem_strain[e];
        let eps_vec = [es.eps_xx, es.eps_yy, 0.0];
        let d_eps = elem2d::stress(d, &eps_vec);
        for g in elem2d::gauss_points(self.mesh.kind, &c, self.order()) {
            let wt = g.w * self.thickness;
            for a in 0..nn {
                let (bx, by) = (g.dndx[a][0], g.dndx[a][1]);
                fe[2 * a] += wt * (bx * d_eps[0] + by * d_eps[2]);
                fe[2 * a + 1] += wt * (by * d_eps[1] + bx * d_eps[2]);
            }
        }
        fe
    }

    /// Executes layer-by-layer element-birth solve, then sacrificial support release.
    pub fn solve(&self) -> Result<Lpbf2dResult, String> {
        let mut cache = LpbfSolverCache::default();
        Ok(self.solve_internal(None, &mut cache)?.0)
    }

    /// Solves the 2D LPBF layer-birth build and computes per-layer recoater clearance (`+y` upward).
    pub fn solve_with_recoater_check(
        &self,
        layer_thickness_m: f64,
    ) -> Result<(Lpbf2dResult, RecoaterClearanceReport), String> {
        let mut cache = LpbfSolverCache::default();
        let (res, peaks) = self.solve_internal(Some(layer_thickness_m), &mut cache)?;
        Ok((res, RecoaterClearanceReport::from_layer_peaks(layer_thickness_m, peaks)))
    }

    fn solve_internal(
        &self,
        track_recoater: Option<f64>,
        cache: &mut LpbfSolverCache,
    ) -> Result<(Lpbf2dResult, Vec<f64>), String> {
        let ne = self.mesh.elems.len();
        if self.elem_layer.len() != ne || self.elem_strain.len() != ne {
            return Err("elem_layer and elem_strain lengths must match element count".into());
        }
        let d = self.d_mat();
        let ndof = 2 * self.mesh.nodes.len();
        let max_layer = self.elem_layer.iter().copied().max().unwrap_or(0);

        // Precompute element stiffness, inherent load, and DOF connectivity once per build.
        let mut elem_ke: Vec<Vec<f64>> = Vec::with_capacity(ne);
        let mut elem_fe: Vec<Vec<f64>> = Vec::with_capacity(ne);
        let mut elem_dofs_all: Vec<Vec<usize>> = Vec::with_capacity(ne);
        for e in 0..ne {
            let c = self.mesh.elem_coords(e);
            elem_ke.push(elem2d::stiffness(self.mesh.kind, &c, &d, self.thickness, self.order()));
            elem_fe.push(self.elem_inherent_load(e, &d));
            elem_dofs_all.push(self.elem_dofs(e));
        }

        let mut build_fixed = vec![false; ndof];
        for k in 0..ndof {
            build_fixed[k] = self.base_fixed[k] || self.support_fixed[k];
        }
        let red_build = Reduction::new(&build_fixed);
        let mut pat_build = FixedPattern::build(ne, |e| elem_dofs_all[e].clone(), &red_build);

        let mut u_build = vec![0.0; ndof];
        let mut u_birth_layer: Vec<Vec<f64>> = vec![vec![0.0; ndof]; max_layer + 1];
        let mut active_elems = Vec::with_capacity(ne);
        let mut dof_active = vec![false; ndof];
        let mut rhs = vec![0.0; ndof];
        let mut du = vec![0.0; ndof];
        let mut layer_max_upward = Vec::with_capacity(max_layer + 1);
        for layer in 0..=max_layer {
            u_birth_layer[layer] = u_build.clone();
            let mut new_elems = Vec::new();
            for e in 0..ne {
                if self.elem_layer[e] == layer {
                    active_elems.push(e);
                    new_elems.push(e);
                    for &dof in &elem_dofs_all[e] {
                        dof_active[dof] = true;
                    }
                }
            }
            if new_elems.is_empty() {
                if track_recoater.is_some() {
                    layer_max_upward.push(0.0);
                }
                continue;
            }
            if red_build.n_free() > 0 {
                pat_build.clear_values();
                for &e in &active_elems {
                    pat_build.scatter_elem(e, &elem_ke[e]);
                }
                // Decouple inactive free DOFs with unit diagonal so symbolic factorization is
                // reused identically across all build layers via `refactor_values`.
                for (r, &g) in red_build.free.iter().enumerate() {
                    if !dof_active[g as usize] {
                        pat_build.trips[pat_build.diag_slots[r] as usize].2 = 1.0;
                    }
                }
                rhs.fill(0.0);
                for &e in &new_elems {
                    let fe = &elem_fe[e];
                    for (a, &dof) in elem_dofs_all[e].iter().enumerate() {
                        rhs[dof] += fe[a];
                    }
                }
                let rr = red_build.gather(&rhs);
                match &mut cache.build_solver {
                    Some(s) => s.refactor_values(red_build.n_free(), &pat_build.trips, true)?,
                    None => {
                        cache.build_solver = Some(DirectSolver::factor(red_build.n_free(), &pat_build.trips, true)?);
                    }
                }
                let xr = cache.build_solver.as_ref().unwrap().solve(&rr);
                du.fill(0.0);
                red_build.scatter(&xr, &mut du);
                for k in 0..ndof {
                    u_build[k] += du[k];
                }
            }
            if track_recoater.is_some() {
                let mut max_up = 0.0_f64;
                for n in 0..self.mesh.nodes.len() {
                    let uy_dof = 2 * n + 1;
                    if dof_active[uy_dof] {
                        max_up = max_up.max(u_build[uy_dof]);
                    }
                }
                layer_max_upward.push(max_up);
            }
        }

        // Release sacrificial support DOFs (and remove support elements if tagged)
        let kept_elems: Vec<usize> = (0..ne).filter(|&e| !self.is_support[e]).collect();
        let all_elems: Vec<usize> = (0..ne).collect();
        let release_elems = if kept_elems.is_empty() { &all_elems } else { &kept_elems };

        // Internal residual of kept elements using true post-birth displacement (u_build - u_birth[layer])
        let mut ku_minus_f = vec![0.0; ndof];
        for &e in release_elems {
            let ke = &elem_ke[e];
            let fe = &elem_fe[e];
            let dofs = &elem_dofs_all[e];
            let ub = &u_birth_layer[self.elem_layer[e]];
            let m = dofs.len();
            for i in 0..m {
                let mut ku_i = 0.0;
                for j in 0..m {
                    ku_i += ke[i * m + j] * (u_build[dofs[j]] - ub[dofs[j]]);
                }
                ku_minus_f[dofs[i]] += ku_i - fe[i];
            }
        }

        let mut u_released = u_build.clone();
        if self.support_fixed.iter().any(|&f| f) || self.is_support.iter().any(|&s| s) {
            let mut rel_active = vec![false; ndof];
            for &e in release_elems {
                for &dof in &elem_dofs_all[e] {
                    rel_active[dof] = true;
                }
            }
            let pinned: Vec<bool> = (0..ndof).map(|k| self.base_fixed[k] || !rel_active[k]).collect();
            let red = Reduction::new(&pinned);
            if red.n_free() > 0 {
                let mut trips: Vec<(u32, u32, f64)> = Vec::new();
                for &e in release_elems {
                    let ke = &elem_ke[e];
                    let dofs = &elem_dofs_all[e];
                    let m = dofs.len();
                    for i in 0..m {
                        let ri = red.map[dofs[i]];
                        if ri == u32::MAX {
                            continue;
                        }
                        for j in 0..m {
                            let rj = red.map[dofs[j]];
                            if rj != u32::MAX {
                                trips.push((ri, rj, ke[i * m + j]));
                            }
                        }
                    }
                }
                let neg_res: Vec<f64> = ku_minus_f.iter().map(|v| -v).collect();
                let rr = red.gather(&neg_res);
                match &mut cache.release_solver {
                    Some(s) => s.refactor_values(red.n_free(), &trips, true)?,
                    None => cache.release_solver = Some(DirectSolver::factor(red.n_free(), &trips, true)?),
                }
                let xr = cache.release_solver.as_ref().unwrap().solve(&rr);
                let mut du_rel = vec![0.0; ndof];
                red.scatter(&xr, &mut du_rel);
                for k in 0..ndof {
                    u_released[k] += du_rel[k];
                }
            }
        }

        // Element stress recovery: sigma = D * (eps(u_released) - eps*)
        let nn = self.mesh.kind.n_nodes();
        let mut stress_elem = Vec::with_capacity(ne);
        let mut von_mises_elem = Vec::with_capacity(ne);
        for e in 0..ne {
            if self.is_support[e] {
                stress_elem.push([0.0; 3]);
                von_mises_elem.push(0.0);
                continue;
            }
            let c = self.mesh.elem_coords(e);
            let ub = &u_birth_layer[self.elem_layer[e]];
            let ue: Vec<f64> = self.elem_dofs(e).iter().map(|&k| u_released[k] - ub[k]).collect();
            let es = self.elem_strain[e];
            let gps = elem2d::gauss_points(self.mesh.kind, &c, self.order());
            let mut s_avg = [0.0; 3];
            let mut w_tot = 0.0;
            for g in &gps {
                let eps = elem2d::strain(g, nn, &ue);
                let eps_el = [eps[0] - es.eps_xx, eps[1] - es.eps_yy, eps[2]];
                let sig = elem2d::stress(&d, &eps_el);
                for r in 0..3 {
                    s_avg[r] += g.w * sig[r];
                }
                w_tot += g.w;
            }
            if w_tot > 0.0 {
                for r in 0..3 {
                    s_avg[r] /= w_tot;
                }
            }
            let sz = match self.plane {
                PlaneKind::Stress => 0.0,
                PlaneKind::Strain => self.mat.poisson * (s_avg[0] + s_avg[1]) - self.mat.young_pa * es.eps_zz,
            };
            let vm = (0.5
                * ((s_avg[0] - s_avg[1]).powi(2)
                    + (s_avg[1] - sz).powi(2)
                    + (sz - s_avg[0]).powi(2)
                    + 6.0 * s_avg[2].powi(2)))
            .sqrt();
            stress_elem.push(s_avg);
            von_mises_elem.push(vm);
        }

        let max_displacement_m = u_released.chunks_exact(2).map(|u| u[0].hypot(u[1])).fold(0.0_f64, f64::max);

        Ok((Lpbf2dResult { u_build, u_released, stress_elem, von_mises_elem, max_displacement_m }, layer_max_upward))
    }

    /// Iterative geometric pre-distortion compensation: $\mathbf{x}_{\text{comp}} = \mathbf{x}_{\text{nom}} - \alpha \mathbf{u}_{\text{distort}}$.
    ///
    /// Returns `(compensated_nodes, compensation_history)`.
    pub fn compensate_geometry(
        &self,
        max_iters: usize,
        alpha: f64,
        tol_m: f64,
    ) -> Result<(Vec<[f64; 2]>, Vec<CompensationStep>), String> {
        let nom = self.mesh.nodes.clone();
        let mut solver = self.clone();
        let mut cache = LpbfSolverCache::default();
        let mut history = Vec::new();
        for iter in 0..max_iters.max(1) {
            let (res, _) = solver.solve_internal(None, &mut cache)?;
            let mut max_err = 0.0_f64;
            let mut sum_sq = 0.0_f64;
            let n = nom.len();
            for i in 0..n {
                let dx = solver.mesh.nodes[i][0] + res.u_released[2 * i] - nom[i][0];
                let dy = solver.mesh.nodes[i][1] + res.u_released[2 * i + 1] - nom[i][1];
                let e = dx.hypot(dy);
                max_err = max_err.max(e);
                sum_sq += e * e;
                solver.mesh.nodes[i][0] -= alpha * dx;
                solver.mesh.nodes[i][1] -= alpha * dy;
            }
            let rms = (sum_sq / n.max(1) as f64).sqrt();
            history.push(CompensationStep { iter, max_error_m: max_err, rms_error_m: rms });
            if max_err <= tol_m {
                break;
            }
        }
        Ok((solver.mesh.nodes, history))
    }
}

/// 3D Hexahedral (Hex8) mesh for arbitrary 3D LPBF parts (bridge, overhang, lattice).
#[derive(Clone, Debug)]
pub struct Lpbf3dMesh {
    pub nodes: Vec<[f64; 3]>,
    /// 8 node indices per hexahedron in standard right-handed bottom-to-top order.
    pub elems: Vec<[usize; 8]>,
}

impl Lpbf3dMesh {
    /// Generates a structured 3D Hex8 box mesh on `[0, lx] x [0, ly] x [0, lz]`.
    pub fn structured_box(lx: f64, ly: f64, lz: f64, nx: usize, ny: usize, nz: usize) -> Self {
        let mut nodes = Vec::with_capacity((nx + 1) * (ny + 1) * (nz + 1));
        for k in 0..=nz {
            let z = lz * k as f64 / nz as f64;
            for j in 0..=ny {
                let y = ly * j as f64 / ny as f64;
                for i in 0..=nx {
                    let x = lx * i as f64 / nx as f64;
                    nodes.push([x, y, z]);
                }
            }
        }
        let nid = |i: usize, j: usize, k: usize| (k * (ny + 1) + j) * (nx + 1) + i;
        let mut elems = Vec::with_capacity(nx * ny * nz);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    elems.push([
                        nid(i, j, k),
                        nid(i + 1, j, k),
                        nid(i + 1, j + 1, k),
                        nid(i, j + 1, k),
                        nid(i, j, k + 1),
                        nid(i + 1, j, k + 1),
                        nid(i + 1, j + 1, k + 1),
                        nid(i, j + 1, k + 1),
                    ]);
                }
            }
        }
        Self { nodes, elems }
    }
}

/// Output of a 3D Hex8 LPBF inherent-strain simulation.
#[derive(Clone, Debug)]
pub struct Lpbf3dResult {
    pub u_build: Vec<f64>,
    pub u_released: Vec<f64>,
    pub von_mises_elem: Vec<f64>,
    pub max_displacement_m: f64,
}

/// 3D Hex8 layer-by-layer element-birth inherent-strain FEM solver (`faer` sparse).
#[derive(Clone, Debug)]
pub struct Lpbf3dSolver {
    pub mesh: Lpbf3dMesh,
    pub mat: LpbfMaterial,
    pub elem_layer: Vec<usize>,
    pub elem_strain: Vec<InherentStrain>,
    pub is_support: Vec<bool>,
    pub base_fixed: Vec<bool>,
    pub support_fixed: Vec<bool>,
}

const HEX8_CORNERS: [[f64; 3]; 8] = [
    [-1.0, -1.0, -1.0],
    [1.0, -1.0, -1.0],
    [1.0, 1.0, -1.0],
    [-1.0, 1.0, -1.0],
    [-1.0, -1.0, 1.0],
    [1.0, -1.0, 1.0],
    [1.0, 1.0, 1.0],
    [-1.0, 1.0, 1.0],
];

fn hex8_shape_grad(coords: &[[f64; 3]; 8], xi: f64, eta: f64, zeta: f64) -> Option<([[f64; 3]; 8], f64)> {
    let mut dn_nat = [[0.0; 3]; 8];
    for a in 0..8 {
        let (sx, sy, sz) = (HEX8_CORNERS[a][0], HEX8_CORNERS[a][1], HEX8_CORNERS[a][2]);
        dn_nat[a][0] = 0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta);
        dn_nat[a][1] = 0.125 * sy * (1.0 + sx * xi) * (1.0 + sz * zeta);
        dn_nat[a][2] = 0.125 * sz * (1.0 + sx * xi) * (1.0 + sy * eta);
    }
    let mut jac = [[0.0; 3]; 3];
    for a in 0..8 {
        for r in 0..3 {
            for s in 0..3 {
                jac[s][r] += dn_nat[a][s] * coords[a][r];
            }
        }
    }
    let det = jac[0][0] * (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1])
        - jac[0][1] * (jac[1][0] * jac[2][2] - jac[1][2] * jac[2][0])
        + jac[0][2] * (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0]);
    if !(det > 0.0) {
        return None;
    }
    let inv_j = [
        [
            (jac[1][1] * jac[2][2] - jac[1][2] * jac[2][1]) / det,
            (jac[0][2] * jac[2][1] - jac[0][1] * jac[2][2]) / det,
            (jac[0][1] * jac[1][2] - jac[0][2] * jac[1][1]) / det,
        ],
        [
            (jac[1][2] * jac[2][0] - jac[1][0] * jac[2][2]) / det,
            (jac[0][0] * jac[2][2] - jac[0][2] * jac[2][0]) / det,
            (jac[0][2] * jac[1][0] - jac[0][0] * jac[1][2]) / det,
        ],
        [
            (jac[1][0] * jac[2][1] - jac[1][1] * jac[2][0]) / det,
            (jac[0][1] * jac[2][0] - jac[0][0] * jac[2][1]) / det,
            (jac[0][0] * jac[1][1] - jac[0][1] * jac[1][0]) / det,
        ],
    ];
    let mut dndx = [[0.0; 3]; 8];
    for a in 0..8 {
        for r in 0..3 {
            dndx[a][r] = inv_j[r][0] * dn_nat[a][0] + inv_j[r][1] * dn_nat[a][1] + inv_j[r][2] * dn_nat[a][2];
        }
    }
    Some((dndx, det))
}

fn hex8_ke_fe(coords: &[[f64; 3]; 8], c6: &C6, eps: InherentStrain) -> ([f64; 24 * 24], [f64; 24]) {
    let g = 1.0 / 3.0_f64.sqrt();
    let gp = [-g, g];
    let mut ke = [0.0; 24 * 24];
    let mut fe = [0.0; 24];
    let eps6 = [eps.eps_xx, eps.eps_yy, eps.eps_zz, 0.0, 0.0, 0.0];
    let mut c_eps = [0.0; 6];
    for i in 0..6 {
        for j in 0..6 {
            c_eps[i] += c6[i][j] * eps6[j];
        }
    }

    for &xi in &gp {
        for &eta in &gp {
            for &zeta in &gp {
                let Some((dndx, det)) = hex8_shape_grad(coords, xi, eta, zeta) else {
                    continue;
                };
                let wt = det;
                // B columns: 24 x 6
                let mut cb = [[0.0; 6]; 24];
                for a in 0..8 {
                    let [bx, by, bz] = dndx[a];
                    for r in 0..6 {
                        cb[3 * a][r] = c6[r][0] * bx + c6[r][4] * bz + c6[r][5] * by;
                        cb[3 * a + 1][r] = c6[r][1] * by + c6[r][3] * bz + c6[r][5] * bx;
                        cb[3 * a + 2][r] = c6[r][2] * bz + c6[r][3] * by + c6[r][4] * bx;
                    }
                    fe[3 * a] += wt * (bx * c_eps[0] + bz * c_eps[4] + by * c_eps[5]);
                    fe[3 * a + 1] += wt * (by * c_eps[1] + bz * c_eps[3] + bx * c_eps[5]);
                    fe[3 * a + 2] += wt * (bz * c_eps[2] + by * c_eps[3] + bx * c_eps[4]);
                }
                for a in 0..8 {
                    let [bx, by, bz] = dndx[a];
                    for col in 0..24 {
                        let v = &cb[col];
                        ke[(3 * a) * 24 + col] += wt * (bx * v[0] + bz * v[4] + by * v[5]);
                        ke[(3 * a + 1) * 24 + col] += wt * (by * v[1] + bz * v[3] + bx * v[5]);
                        ke[(3 * a + 2) * 24 + col] += wt * (bz * v[2] + by * v[3] + bx * v[4]);
                    }
                }
            }
        }
    }
    (ke, fe)
}

impl Lpbf3dSolver {
    pub fn new(mesh: Lpbf3dMesh, mat: LpbfMaterial, elem_layer: Vec<usize>, elem_strain: Vec<InherentStrain>) -> Self {
        let ne = mesh.elems.len();
        let ndof = 3 * mesh.nodes.len();
        Self {
            mesh,
            mat,
            elem_layer,
            elem_strain,
            is_support: vec![false; ne],
            base_fixed: vec![false; ndof],
            support_fixed: vec![false; ndof],
        }
    }

    fn elem_coords(&self, e: usize) -> [[f64; 3]; 8] {
        let en = self.mesh.elems[e];
        [
            self.mesh.nodes[en[0]],
            self.mesh.nodes[en[1]],
            self.mesh.nodes[en[2]],
            self.mesh.nodes[en[3]],
            self.mesh.nodes[en[4]],
            self.mesh.nodes[en[5]],
            self.mesh.nodes[en[6]],
            self.mesh.nodes[en[7]],
        ]
    }

    fn elem_dofs(&self, e: usize) -> [usize; 24] {
        let en = self.mesh.elems[e];
        let mut d = [0usize; 24];
        for (a, &n) in en.iter().enumerate() {
            d[3 * a] = 3 * n;
            d[3 * a + 1] = 3 * n + 1;
            d[3 * a + 2] = 3 * n + 2;
        }
        d
    }

    pub fn solve(&self) -> Result<Lpbf3dResult, String> {
        let mut cache = LpbfSolverCache::default();
        Ok(self.solve_internal(None, &mut cache)?.0)
    }

    /// Solves the 3D LPBF layer-birth build and computes per-layer recoater clearance (`+z` upward).
    pub fn solve_with_recoater_check(
        &self,
        layer_thickness_m: f64,
    ) -> Result<(Lpbf3dResult, RecoaterClearanceReport), String> {
        let mut cache = LpbfSolverCache::default();
        let (res, peaks) = self.solve_internal(Some(layer_thickness_m), &mut cache)?;
        Ok((res, RecoaterClearanceReport::from_layer_peaks(layer_thickness_m, peaks)))
    }

    fn solve_internal(
        &self,
        track_recoater: Option<f64>,
        cache: &mut LpbfSolverCache,
    ) -> Result<(Lpbf3dResult, Vec<f64>), String> {
        let ne = self.mesh.elems.len();
        if self.elem_layer.len() != ne || self.elem_strain.len() != ne {
            return Err("3D element layer and strain vector lengths must match element count".into());
        }
        let c6 = mat::iso3d(self.mat.young_pa, self.mat.poisson);
        let ndof = 3 * self.mesh.nodes.len();
        let max_layer = self.elem_layer.iter().copied().max().unwrap_or(0);

        let mut elem_data = Vec::with_capacity(ne);
        for e in 0..ne {
            elem_data.push(hex8_ke_fe(&self.elem_coords(e), &c6, self.elem_strain[e]));
        }

        let mut build_fixed = vec![false; ndof];
        for k in 0..ndof {
            build_fixed[k] = self.base_fixed[k] || self.support_fixed[k];
        }
        let red_build = Reduction::new(&build_fixed);
        let mut pat_build = FixedPattern::build(ne, |e| self.elem_dofs(e).to_vec(), &red_build);

        let mut u_build = vec![0.0; ndof];
        let mut u_birth_layer: Vec<Vec<f64>> = vec![vec![0.0; ndof]; max_layer + 1];
        let mut active_elems = Vec::with_capacity(ne);
        let mut dof_active = vec![false; ndof];
        let mut rhs = vec![0.0; ndof];
        let mut du = vec![0.0; ndof];
        let mut layer_max_upward = Vec::with_capacity(max_layer + 1);
        for layer in 0..=max_layer {
            u_birth_layer[layer] = u_build.clone();
            let mut new_elems = Vec::new();
            for e in 0..ne {
                if self.elem_layer[e] == layer {
                    active_elems.push(e);
                    new_elems.push(e);
                    for dof in self.elem_dofs(e) {
                        dof_active[dof] = true;
                    }
                }
            }
            if new_elems.is_empty() {
                if track_recoater.is_some() {
                    layer_max_upward.push(0.0);
                }
                continue;
            }
            if red_build.n_free() > 0 {
                pat_build.clear_values();
                for &e in &active_elems {
                    pat_build.scatter_elem(e, &elem_data[e].0);
                }
                for (r, &g) in red_build.free.iter().enumerate() {
                    if !dof_active[g as usize] {
                        pat_build.trips[pat_build.diag_slots[r] as usize].2 = 1.0;
                    }
                }
                rhs.fill(0.0);
                for &e in &new_elems {
                    let dofs = self.elem_dofs(e);
                    let fe = &elem_data[e].1;
                    for i in 0..24 {
                        rhs[dofs[i]] += fe[i];
                    }
                }
                let rr = red_build.gather(&rhs);
                match &mut cache.build_solver {
                    Some(s) => s.refactor_values(red_build.n_free(), &pat_build.trips, true)?,
                    None => {
                        cache.build_solver = Some(DirectSolver::factor(red_build.n_free(), &pat_build.trips, true)?);
                    }
                }
                let xr = cache.build_solver.as_ref().unwrap().solve(&rr);
                du.fill(0.0);
                red_build.scatter(&xr, &mut du);
                for k in 0..ndof {
                    u_build[k] += du[k];
                }
            }
            if track_recoater.is_some() {
                let mut max_up = 0.0_f64;
                for n in 0..self.mesh.nodes.len() {
                    let uz_dof = 3 * n + 2;
                    if dof_active[uz_dof] {
                        max_up = max_up.max(u_build[uz_dof]);
                    }
                }
                layer_max_upward.push(max_up);
            }
        }

        // Support release
        let kept_elems: Vec<usize> = (0..ne).filter(|&e| !self.is_support[e]).collect();
        let all_elems: Vec<usize> = (0..ne).collect();
        let release_elems = if kept_elems.is_empty() { &all_elems } else { &kept_elems };
        let mut u_released = u_build.clone();
        if self.support_fixed.iter().any(|&f| f) || self.is_support.iter().any(|&s| s) {
            let mut rel_active = vec![false; ndof];
            let mut res_neg = vec![0.0; ndof];
            for &e in release_elems {
                let dofs = self.elem_dofs(e);
                let (ke, fe) = &elem_data[e];
                let ub = &u_birth_layer[self.elem_layer[e]];
                for i in 0..24 {
                    rel_active[dofs[i]] = true;
                    let mut ku_i = 0.0;
                    for j in 0..24 {
                        ku_i += ke[i * 24 + j] * (u_build[dofs[j]] - ub[dofs[j]]);
                    }
                    res_neg[dofs[i]] += fe[i] - ku_i;
                }
            }
            let pinned: Vec<bool> = (0..ndof).map(|k| self.base_fixed[k] || !rel_active[k]).collect();
            let red = Reduction::new(&pinned);
            if red.n_free() > 0 {
                let mut trips = Vec::new();
                for &e in release_elems {
                    let dofs = self.elem_dofs(e);
                    let ke = &elem_data[e].0;
                    for i in 0..24 {
                        let ri = red.map[dofs[i]];
                        if ri == u32::MAX {
                            continue;
                        }
                        for j in 0..24 {
                            let rj = red.map[dofs[j]];
                            if rj != u32::MAX {
                                trips.push((ri, rj, ke[i * 24 + j]));
                            }
                        }
                    }
                }
                let rr = red.gather(&res_neg);
                match &mut cache.release_solver {
                    Some(s) => s.refactor_values(red.n_free(), &trips, true)?,
                    None => cache.release_solver = Some(DirectSolver::factor(red.n_free(), &trips, true)?),
                }
                let xr = cache.release_solver.as_ref().unwrap().solve(&rr);
                du.fill(0.0);
                red.scatter(&xr, &mut du);
                for k in 0..ndof {
                    u_released[k] += du[k];
                }
            }
        }

        // Element-center von Mises residual stress recovery
        let mut von_mises_elem = vec![0.0; ne];
        for e in 0..ne {
            if self.is_support[e] {
                continue;
            }
            let coords = self.elem_coords(e);
            let Some((dndx, _)) = hex8_shape_grad(&coords, 0.0, 0.0, 0.0) else {
                continue;
            };
            let dofs = self.elem_dofs(e);
            let ub = &u_birth_layer[self.elem_layer[e]];
            let mut eps = [0.0; 6];
            for a in 0..8 {
                let [ux, uy, uz] = [
                    u_released[dofs[3 * a]] - ub[dofs[3 * a]],
                    u_released[dofs[3 * a + 1]] - ub[dofs[3 * a + 1]],
                    u_released[dofs[3 * a + 2]] - ub[dofs[3 * a + 2]],
                ];
                let [bx, by, bz] = dndx[a];
                eps[0] += bx * ux;
                eps[1] += by * uy;
                eps[2] += bz * uz;
                eps[3] += by * uz + bz * uy;
                eps[4] += bx * uz + bz * ux;
                eps[5] += bx * uy + by * ux;
            }
            let es = self.elem_strain[e];
            eps[0] -= es.eps_xx;
            eps[1] -= es.eps_yy;
            eps[2] -= es.eps_zz;
            let mut sig = [0.0; 6];
            for i in 0..6 {
                for j in 0..6 {
                    sig[i] += c6[i][j] * eps[j];
                }
            }
            von_mises_elem[e] = (0.5
                * ((sig[0] - sig[1]).powi(2)
                    + (sig[1] - sig[2]).powi(2)
                    + (sig[2] - sig[0]).powi(2)
                    + 6.0 * (sig[3].powi(2) + sig[4].powi(2) + sig[5].powi(2))))
            .sqrt();
        }

        let max_displacement_m = u_released
            .chunks_exact(3)
            .map(|u| (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]).sqrt())
            .fold(0.0_f64, f64::max);

        Ok((Lpbf3dResult { u_build, u_released, von_mises_elem, max_displacement_m }, layer_max_upward))
    }

    /// Iterative 3D pre-distortion compensation: $\mathbf{x}_{\text{comp}} = \mathbf{x}_{\text{nom}} - \alpha (\mathbf{x}_{\text{comp}} + \mathbf{u} - \mathbf{x}_{\text{nom}})$.
    pub fn compensate_geometry(
        &self,
        max_iters: usize,
        alpha: f64,
        tol_m: f64,
    ) -> Result<(Vec<[f64; 3]>, Vec<CompensationStep>), String> {
        let nom = self.mesh.nodes.clone();
        let mut solver = self.clone();
        let mut cache = LpbfSolverCache::default();
        let mut history = Vec::new();
        for iter in 0..max_iters.max(1) {
            let (res, _) = solver.solve_internal(None, &mut cache)?;
            let mut max_err = 0.0_f64;
            let mut sum_sq = 0.0_f64;
            let n = nom.len();
            for i in 0..n {
                let dx = solver.mesh.nodes[i][0] + res.u_released[3 * i] - nom[i][0];
                let dy = solver.mesh.nodes[i][1] + res.u_released[3 * i + 1] - nom[i][1];
                let dz = solver.mesh.nodes[i][2] + res.u_released[3 * i + 2] - nom[i][2];
                let e = (dx * dx + dy * dy + dz * dz).sqrt();
                max_err = max_err.max(e);
                sum_sq += e * e;
                solver.mesh.nodes[i][0] -= alpha * dx;
                solver.mesh.nodes[i][1] -= alpha * dy;
                solver.mesh.nodes[i][2] -= alpha * dz;
            }
            let rms = (sum_sq / n.max(1) as f64).sqrt();
            history.push(CompensationStep { iter, max_error_m: max_err, rms_error_m: rms });
            if max_err <= tol_m {
                break;
            }
        }
        Ok((solver.mesh.nodes, history))
    }
}
