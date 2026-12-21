//! Tier 1 2D Axisymmetric Singularity-Free Magnetostatics & MQS ($u = r A_\phi$) FEM solver on `Tri3` and `Tri6`.
//!
//! Coordinates are $(r, z)$ in the meridional half-plane ($r \ge 0$). Defining the modified flux
//! function $u(r, z) = r A_\phi(r, z) = \Phi(r, z)/(2\pi)$ eliminates the $1/r$ axis singularity:
//! $$B_r = -\frac{1}{r}\frac{\partial u}{\partial z}, \qquad B_z = \frac{1}{r}\frac{\partial u}{\partial r}, \qquad |\mathbf{B}|^2 = \frac{1}{r^2}|\nabla_{rz} u|^2.$$
//!
//! Weighted weak form (divided by $2\pi$):
//! $$\int_\Omega \frac{\nu(|\mathbf{B}|)}{r}\nabla_{rz} u \cdot \nabla_{rz} v\, dr\,dz + \int_\Omega \frac{\sigma}{r}\frac{\partial u}{\partial t} v\, dr\,dz = \int_\Omega J_\phi v\, dr\,dz + \int_{\Omega_{\text{PM}}} \left(M_z\frac{\partial v}{\partial r} - M_r\frac{\partial v}{\partial z}\right) dr\,dz.$$
//!
//! Axis regularity: $u|_{r=0} = 0$ is enforced automatically; interior Dunavant quadrature ($r_q > 0$)
//! avoids $1/0$; on-axis $B_z(0, z)$ uses L'Hôpital's rule $\partial^2 u/\partial r^2|_{r=0}$ on `Tri6`
//! and quadratic-patch / non-axis extrapolation on `Tri3`.

use super::fem2d::{
    DofMap, HarmonicExcitation, TransientExcitation, TriElemGeom, build_tri_elem_geoms, edge1d_quad3, eval_tri_gp,
    mix_u64, shape_edge2, shape_edge3, tri3_quad, tri6_quad, validate_tri_mesh,
};
use super::linalg::{SparseComplexCache, SparseRealCache};
use super::materials::MagMaterial;
use super::{NU0, sweep_worker_count};
use crate::circuit::engine::Coef;
use crate::fe::Mesh;
use faer::Mat;
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use std::collections::HashMap;
use std::f64::consts::PI;

/// Region material and source specification in a 2D axisymmetric $(r, z)$ domain.
#[derive(Clone, Debug)]
pub struct RegionPropAxi {
    pub mat: MagMaterial,
    pub sigma_override: Option<f64>,
    pub temp_c: f64,
    /// Unit magnetization direction `[mr, mz]` in the $(r, z)$ meridional plane.
    pub pm_dir: Option<[f64; 2]>,
    /// Imposed azimuthal current density $J_\phi$ [A/m²].
    pub j_src: f64,
    /// Axial translational velocity $v_z$ [m/s] for motional eddy-current advection
    /// ($\mathbf{v}\times\mathbf{B} = +v_z B_r \hat{\mathbf{e}}_\phi = -\frac{v_z}{r}\frac{\partial u}{\partial z}\hat{\mathbf{e}}_\phi$)
    /// stabilized with Hughes–Brooks SUPG along $z$. Defaults to `0.0`.
    pub vel_z: f64,
}

impl Default for RegionPropAxi {
    fn default() -> Self {
        Self { mat: MagMaterial::air(), sigma_override: None, temp_c: 25.0, pm_dir: None, j_src: 0.0, vel_z: 0.0 }
    }
}

/// Computes the Hughes–Brooks SUPG stabilization parameter
/// $\tau_{\text{SUPG}} = \frac{h_z}{2|v_z|}\left(\coth(\text{Pe}) - \frac{1}{\text{Pe}}\right)$ [s]
/// where $\text{Pe} = \frac{|v_z| h_z \sigma \mu}{2}$, $\mu = 1/\nu$.
#[inline]
fn eval_supg_tau(h_z: f64, vel_z: f64, sigma: f64, nu: f64) -> f64 {
    let va = vel_z.abs();
    if va <= 1e-15 || sigma <= 0.0 || h_z <= 0.0 {
        return 0.0;
    }
    let pe = 0.5 * va * h_z * sigma / nu.max(1e-30);
    let xi = if pe < 1e-3 {
        pe / 3.0 - (pe * pe * pe) / 45.0
    } else if pe > 20.0 {
        1.0 - 1.0 / pe
    } else {
        1.0 / pe.tanh() - 1.0 / pe
    };
    (0.5 * h_z / va * xi).max(0.0)
}

/// Element characteristic length along the axial ($z$) direction: $h_z = 2 / \sum_a |\partial N_a / \partial z|$.
#[inline]
fn elem_hz(dn: &[[f64; 2]], nloc: usize) -> f64 {
    let mut sum = 0.0;
    for a in 0..nloc {
        sum += dn[a][1].abs();
    }
    if sum > 1e-30 { 2.0 / sum } else { 0.0 }
}

impl RegionPropAxi {
    pub fn effective_sigma(&self) -> f64 {
        if let Some(s) = self.sigma_override {
            return s.max(0.0);
        }
        self.mat.sigma_at(self.temp_c)
    }
}

/// Boundary condition for 2D axisymmetric $u = r A_\phi$ FEM.
#[derive(Clone, Debug)]
pub enum BcAxi {
    /// Fixed $u = r A_\phi$ [Wb / (2π)] on `nodes`. (Axis $r = 0$ is pinned automatically.)
    Dirichlet { nodes: Vec<u32>, values: Vec<f64> },
    /// Far-field spherical asymptotic Kelvin/Robin condition on outer edges `[n0, n1, mid_or_u32max]`
    /// centered at `[0.0, z_center]`.
    KelvinRobin { edges: Vec<[u32; 3]>, z_center: f64, radius: Option<f64> },
    /// Prescribed surface tangential magnetic field $H_t$ (`(\nu/r) \partial u / \partial n = h_t`) [A/m].
    Neumann { edges: Vec<[u32; 3]>, h_t: f64 },
}

/// Stranded coil or solid circular-loop conductor in 2D axisymmetric $(r, z)$.
#[derive(Clone, Debug)]
pub struct WindingAxi {
    pub name: String,
    /// `(region_id, polarity_sign)` pairs (`+1.0` or `-1.0`).
    pub arms: Vec<(u32, f64)>,
    pub turns: f64,
    pub solid: bool,
    pub sigma: f64,
    pub r_dc: f64,
    pub r_end: f64,
    pub l_end: f64,
    pub alpha_r: f64,
    pub t_ref: f64,
    pub temp_c: f64,
}

impl Default for WindingAxi {
    fn default() -> Self {
        Self {
            name: "Coil".into(),
            arms: vec![],
            turns: 1.0,
            solid: false,
            sigma: 5.8e7,
            r_dc: 0.0,
            r_end: 0.0,
            l_end: 0.0,
            alpha_r: 0.00393,
            t_ref: 25.0,
            temp_c: 25.0,
        }
    }
}

impl WindingAxi {
    pub fn resistance_at_temp(&self) -> f64 {
        let factor = (1.0 + self.alpha_r * (self.temp_c - self.t_ref)).max(0.05);
        if self.solid { self.r_end * factor } else { (self.r_dc + self.r_end) * factor }
    }

    pub fn sigma_at_temp(&self) -> f64 {
        if self.sigma <= 0.0 {
            return 0.0;
        }
        let factor = (1.0 + self.alpha_r * (self.temp_c - self.t_ref)).max(0.05);
        self.sigma / factor
    }
}

/// Point field sample in $(r, z)$ coordinates.
#[derive(Clone, Copy, Debug, Default)]
pub struct AxiFieldSample {
    pub u: f64,
    pub a_phi: f64,
    pub b: [f64; 2], // [Br, Bz]
    pub h: [f64; 2], // [Hr, Hz]
    pub j_phi: f64,
    pub region: u32,
}

/// Solved static or transient 2D axisymmetric field state.
#[derive(Clone, Debug, Default)]
pub struct AxiSolution {
    pub u: Vec<f64>,
    /// Element centroid flux density $[B_r, B_z]$ [T].
    pub elem_b: Vec<[f64; 2]>,
    /// Element centroid field strength $[H_r, H_z]$ [A/m].
    pub elem_h: Vec<[f64; 2]>,
    /// Element centroid azimuthal current density $J_\phi$ [A/m²].
    pub elem_jphi: Vec<f64>,
    pub elem_eddy_loss: Vec<f64>,
    /// Per-element permanent-magnet demagnetization margin `100 * (1 + H_par / H_cj)` [%]
    /// (`100.0` for non-magnet elements; `< 0` indicates irreversible demagnetization).
    pub elem_demag_margin_pct: Vec<f64>,
    pub max_b: f64,
    pub total_energy: f64,
    pub total_coenergy: f64,
    pub total_eddy_loss: f64,
    pub winding_currents: Vec<f64>,
    pub winding_voltages: Vec<f64>,
    pub winding_flux_linkage: Vec<f64>,
    pub winding_copper_loss: Vec<f64>,
    pub pm_min_demag_margin_pct: f64,
    pub pm_demagnetized: bool,
    pub newton_iters: usize,
}

/// Solved time-harmonic 2D axisymmetric complex MQS state.
#[derive(Clone, Debug, Default)]
pub struct AxiHarmonicSolution {
    pub omega: f64,
    pub u: Vec<C64>,
    pub elem_b: Vec<[C64; 2]>,
    pub elem_h: Vec<[C64; 2]>,
    pub elem_jphi: Vec<C64>,
    pub elem_eddy_loss: Vec<f64>,
    /// Time-averaged volumetric magnetic hysteresis loss density
    /// $\frac{1}{2}\omega \operatorname{Im}(\tilde{\nu}) |\tilde{\mathbf{B}}|^2$ [W/m³]
    /// (zero when `mu_r_imag == 0`).
    pub elem_hyst_loss: Vec<f64>,
    pub max_b: f64,
    pub total_eddy_loss: f64,
    pub total_hyst_loss: f64,
    pub winding_currents: Vec<C64>,
    pub winding_voltages: Vec<C64>,
    pub winding_flux_linkage: Vec<C64>,
}

#[derive(Clone, Debug)]
struct CompiledAxiArm {
    region: u32,
    polarity: f64,
    area: f64,
    vec_full: Vec<f64>,
    vec_free: Vec<f64>,
    g_arm: f64,
}

#[derive(Clone, Debug)]
struct CompiledAxiWinding {
    arms: Vec<CompiledAxiArm>,
}

/// 2D Axisymmetric Singularity-Free $u = r A_\phi$ Finite Element Solver.
#[derive(Clone, Debug)]
pub struct AxiModel {
    pub mesh: Mesh,
    pub nodes: Vec<[f64; 2]>, // [r, z]
    pub elems: Vec<Vec<usize>>,
    pub is_tri6: bool,
    pub regions: HashMap<u32, RegionPropAxi>,
    pub elem_pm_dir: Vec<Option<[f64; 2]>>,
    pub bcs: Vec<BcAxi>,
    pub windings: Vec<WindingAxi>,

    l_char: f64,
    pub axis_nodes: Vec<usize>,
    pub(crate) dof_map: DofMap,
    compiled_windings: Vec<CompiledAxiWinding>,
    robin_trips: Vec<(usize, usize, f64)>,
    neumann_rhs: Vec<f64>,
    mass_trips: Vec<(usize, usize, f64)>,
    elem_geom: Vec<TriElemGeom>,

    u_curr: Vec<f64>,
    u_prev: Vec<f64>,
    u_prev2: Vec<f64>,
    du_dt_prev: Vec<f64>,
    i_curr: Vec<f64>,
    i_prev: Vec<f64>,
    i_prev2: Vec<f64>,
    di_dt_prev: Vec<f64>,
    psi_curr: Vec<f64>,
    psi_prev: Vec<f64>,
    psi_prev2: Vec<f64>,
    dpsi_dt_prev: Vec<f64>,

    cache_real: SparseRealCache,
    cache_ind: SparseRealCache,
    cache_cplx: SparseComplexCache,
    lin_f_mag0: Option<(u64, Vec<f64>)>,
    lin_inductance: Option<(u64, Vec<Vec<f64>>)>,
    pub(crate) rt_newton_tol: Option<f64>,
    epoch: u64,
    prepared: bool,
}

impl AxiModel {
    pub fn new(mesh: Mesh) -> Result<Self, String> {
        let (mut nodes, elems, is_tri6) = validate_tri_mesh(&mesh)?;
        let mut r_max = 0.0f64;
        let mut z_min = f64::INFINITY;
        let mut z_max = f64::NEG_INFINITY;
        for p in &nodes {
            r_max = r_max.max(p[0].abs());
            z_min = z_min.min(p[1]);
            z_max = z_max.max(p[1]);
        }
        let l_char = r_max.max(z_max - z_min).max(1e-6);
        let mut axis_nodes = Vec::new();
        for (i, p) in nodes.iter_mut().enumerate() {
            if p[0] < -1e-9 * l_char {
                return Err(format!(
                    "axisymmetric mesh node {i} has negative radius r = {} m (must satisfy r >= 0)",
                    p[0]
                ));
            }
            if p[0] <= 1e-11 * l_char {
                p[0] = 0.0;
                axis_nodes.push(i);
            }
        }
        let ne = elems.len();
        let nn = nodes.len();
        Ok(Self {
            mesh,
            nodes,
            elems,
            is_tri6,
            regions: HashMap::new(),
            elem_pm_dir: vec![None; ne],
            bcs: Vec::new(),
            windings: Vec::new(),
            l_char,
            axis_nodes,
            dof_map: DofMap::default(),
            compiled_windings: Vec::new(),
            robin_trips: Vec::new(),
            neumann_rhs: Vec::new(),
            mass_trips: Vec::new(),
            elem_geom: Vec::new(),
            u_curr: vec![0.0; nn],
            u_prev: vec![0.0; nn],
            u_prev2: vec![0.0; nn],
            du_dt_prev: vec![0.0; nn],
            i_curr: Vec::new(),
            i_prev: Vec::new(),
            i_prev2: Vec::new(),
            di_dt_prev: Vec::new(),
            psi_curr: Vec::new(),
            psi_prev: Vec::new(),
            psi_prev2: Vec::new(),
            dpsi_dt_prev: Vec::new(),
            cache_real: SparseRealCache::default(),
            cache_ind: SparseRealCache::default(),
            cache_cplx: SparseComplexCache::default(),
            lin_f_mag0: None,
            lin_inductance: None,
            rt_newton_tol: None,
            epoch: 1,
            prepared: false,
        })
    }

    /// Overrides the Newton-Raphson relative convergence tolerance (`None` restores the strict `1e-11` default).
    pub fn set_rt_newton_tol(&mut self, tol: Option<f64>) {
        self.rt_newton_tol = tol.map(|t| t.clamp(1e-13, 1e-2));
    }

    /// Returns `true` when every region uses a linear reluctivity (constant linear `B(H)` or PM recoil).
    pub fn is_linear(&self) -> bool {
        self.regions.values().all(|r| r.mat.nu_pm().is_some() || r.mat.bh.is_linear())
    }

    /// Returns `true` when any conducting region has nonzero axial motional velocity `vel_z`.
    pub fn has_advection(&self) -> bool {
        self.regions.values().any(|r| r.vel_z != 0.0 && r.effective_sigma() > 0.0)
    }

    pub fn set_region(&mut self, reg: u32, prop: RegionPropAxi) {
        self.regions.insert(reg, prop);
        self.prepared = false;
    }

    pub fn set_elem_pm_dirs(&mut self, dirs: Vec<Option<[f64; 2]>>) -> Result<(), String> {
        if dirs.len() != self.elems.len() {
            return Err("elem_pm_dirs length mismatch".into());
        }
        self.elem_pm_dir = dirs;
        self.lin_f_mag0 = None;
        Ok(())
    }

    pub fn add_bc(&mut self, bc: BcAxi) {
        self.bcs.push(bc);
        self.prepared = false;
    }

    pub fn add_winding(&mut self, w: WindingAxi) -> usize {
        self.windings.push(w);
        self.i_curr.push(0.0);
        self.i_prev.push(0.0);
        self.i_prev2.push(0.0);
        self.di_dt_prev.push(0.0);
        self.prepared = false;
        self.windings.len() - 1
    }

    fn region_of(&self, ei: usize) -> &RegionPropAxi {
        static AIR: std::sync::OnceLock<RegionPropAxi> = std::sync::OnceLock::new();
        let rid = self.mesh.elem_region_of(ei);
        self.regions.get(&rid).unwrap_or_else(|| AIR.get_or_init(RegionPropAxi::default))
    }

    #[inline]
    fn r_floor(&self) -> f64 {
        1e-14 * self.l_char
    }

    pub fn prepare(&mut self) -> Result<(), String> {
        let nn = self.nodes.len();
        let mut dirichlet: Vec<(usize, f64)> = self.axis_nodes.iter().map(|&i| (i, 0.0)).collect();
        for bc in &self.bcs {
            if let BcAxi::Dirichlet { nodes, values } = bc {
                for (k, &nid) in nodes.iter().enumerate() {
                    let v = values.get(k).copied().unwrap_or_else(|| values.first().copied().unwrap_or(0.0));
                    dirichlet.push((nid as usize, v));
                }
            }
        }
        self.dof_map = DofMap::build(nn, &dirichlet, &[])?;

        self.robin_trips.clear();
        self.neumann_rhs = vec![0.0; self.dof_map.n_free];
        let edge_gp = edge1d_quad3();
        let rf = self.r_floor();

        for bc in &self.bcs {
            match bc {
                BcAxi::KelvinRobin { edges, z_center, radius } => {
                    for &ed in edges {
                        let is_q = ed[2] != u32::MAX && self.is_tri6;
                        let idx: Vec<usize> = if is_q {
                            vec![ed[0] as usize, ed[1] as usize, ed[2] as usize]
                        } else {
                            vec![ed[0] as usize, ed[1] as usize]
                        };
                        let pa = self.nodes[idx[0]];
                        let pb = self.nodes[idx[1]];
                        let dr = pb[0] - pa[0];
                        let dz = pb[1] - pa[1];
                        let len = dr.hypot(dz);
                        if len <= 1e-24 {
                            continue;
                        }
                        let mut nr = dz / len;
                        let mut nz = -dr / len;
                        let mid = [0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1])];
                        if mid[0] * nr + (mid[1] - z_center) * nz < 0.0 {
                            nr = -nr;
                            nz = -nz;
                        }
                        for (s, w) in edge_gp {
                            let (n1, xq): (Vec<f64>, [f64; 2]) = if is_q {
                                let (n, _) = shape_edge3(s);
                                let mut p = [0.0; 2];
                                for a in 0..3 {
                                    p[0] += n[a] * self.nodes[idx[a]][0];
                                    p[1] += n[a] * self.nodes[idx[a]][1];
                                }
                                (n.to_vec(), p)
                            } else {
                                let (n, _) = shape_edge2(s);
                                (n.to_vec(), [n[0] * pa[0] + n[1] * pb[0], n[0] * pa[1] + n[1] * pb[1]])
                            };
                            let rq = xq[0].max(rf);
                            let dzc = xq[1] - z_center;
                            let r_sph2 = (rq * rq + dzc * dzc).max(rf * rf);
                            let coeff = if let Some(r_fix) = radius {
                                NU0 / (rq * r_fix.max(1e-12))
                            } else {
                                NU0 * (rq * nr + dzc * nz).max(0.0) / (rq * r_sph2)
                            };
                            let wt = w * len * coeff;
                            for (a, &na) in idx.iter().enumerate() {
                                if let Some(da) = self.dof_map.dof[na] {
                                    for (b, &nb) in idx.iter().enumerate() {
                                        let val = wt * n1[a] * n1[b];
                                        if let Some(db) = self.dof_map.dof[nb] {
                                            self.robin_trips.push((da, db, val));
                                        } else {
                                            self.neumann_rhs[da] -= val * self.dof_map.fixed_val[nb];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                BcAxi::Neumann { edges, h_t } => {
                    for &ed in edges {
                        let is_q = ed[2] != u32::MAX && self.is_tri6;
                        let idx: Vec<usize> = if is_q {
                            vec![ed[0] as usize, ed[1] as usize, ed[2] as usize]
                        } else {
                            vec![ed[0] as usize, ed[1] as usize]
                        };
                        let pa = self.nodes[idx[0]];
                        let pb = self.nodes[idx[1]];
                        let len = (pb[0] - pa[0]).hypot(pb[1] - pa[1]);
                        for (s, w) in edge_gp {
                            let n1: Vec<f64> = if is_q { shape_edge3(s).0.to_vec() } else { shape_edge2(s).0.to_vec() };
                            let wt = w * len * h_t;
                            for (a, &na) in idx.iter().enumerate() {
                                if let Some(da) = self.dof_map.dof[na] {
                                    self.neumann_rhs[da] += wt * n1[a];
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // Precompute conductivity mass matrix \int (sigma / r) N_a N_b dr dz
        self.mass_trips.clear();
        let q3 = tri3_quad();
        let q7 = tri6_quad();
        let qpts: &[(f64, f64, f64)] = if self.is_tri6 { &q7 } else { &q3 };
        let mut region_area: HashMap<u32, f64> = HashMap::new();

        for (ei, elem) in self.elems.iter().enumerate() {
            let rid = self.mesh.elem_region_of(ei);
            let prop = self.region_of(ei);
            let coords: Vec<[f64; 2]> = elem.iter().map(|&k| self.nodes[k]).collect();
            let sigma = prop.effective_sigma();
            let vel_z = prop.vel_z;
            let nloc = elem.len();
            let tau_supg = if vel_z != 0.0 && sigma > 0.0 {
                let (_, dn_c, _, _) = eval_tri_gp(&coords, self.is_tri6, 1.0 / 3.0, 1.0 / 3.0)?;
                let hz = elem_hz(&dn_c, nloc);
                let nu0 = prop.mat.nu_pm().unwrap_or_else(|| prop.mat.bh.eval_nu_dnu(0.0).0);
                eval_supg_tau(hz, vel_z, sigma, nu0)
            } else {
                0.0
            };
            let mut area_e = 0.0;
            for &(xi, eta, wq) in qpts {
                let (nv, dn, xq, detj) = eval_tri_gp(&coords, self.is_tri6, xi, eta)?;
                let rq = xq[0].max(rf);
                let wt = wq * detj;
                area_e += wt;
                if sigma > 0.0 {
                    let wm = wt * sigma / rq;
                    for a in 0..nloc {
                        if let Some(da) = self.dof_map.dof[elem[a]] {
                            let test_a = nv[a] + tau_supg * vel_z * dn[a][1];
                            for b in 0..nloc {
                                if let Some(db) = self.dof_map.dof[elem[b]] {
                                    self.mass_trips.push((da, db, wm * test_a * nv[b]));
                                }
                            }
                        }
                    }
                }
            }
            *region_area.entry(rid).or_insert(0.0) += area_e;
        }

        // Compile windings
        self.compiled_windings.clear();
        let mut solid_bars = 0usize;
        for w in &self.windings {
            let mut arms = Vec::with_capacity(w.arms.len());
            let sigma_w = w.sigma_at_temp();
            for &(reg, pol) in &w.arms {
                let area = region_area.get(&reg).copied().unwrap_or(0.0);
                if area <= 0.0 {
                    return Err(format!("axisymmetric winding '{}' region {reg} has zero area", w.name));
                }
                let mut vec_full = vec![0.0; nn];
                let mut g_arm = 0.0;
                for (ei, elem) in self.elems.iter().enumerate() {
                    if self.mesh.elem_region_of(ei) != reg {
                        continue;
                    }
                    let coords: Vec<[f64; 2]> = elem.iter().map(|&k| self.nodes[k]).collect();
                    for &(xi, eta, wq) in qpts {
                        let (nv, _, xq, detj) = eval_tri_gp(&coords, self.is_tri6, xi, eta)?;
                        let rq = xq[0].max(rf);
                        let wt = wq * detj;
                        if w.solid {
                            let ws = wt * sigma_w / rq;
                            g_arm += ws;
                            for (a, &na) in elem.iter().enumerate() {
                                vec_full[na] += ws * nv[a];
                            }
                        } else {
                            let ws = wt * (pol * w.turns / area);
                            for (a, &na) in elem.iter().enumerate() {
                                vec_full[na] += ws * nv[a];
                            }
                        }
                    }
                }
                let mut vec_free = vec![0.0; self.dof_map.n_free];
                for i in 0..nn {
                    if let Some(d) = self.dof_map.dof[i] {
                        vec_free[d] += vec_full[i];
                    }
                }
                if w.solid {
                    solid_bars += 1;
                }
                arms.push(CompiledAxiArm { region: reg, polarity: pol, area, vec_full, vec_free, g_arm });
            }
            self.compiled_windings.push(CompiledAxiWinding { arms });
        }
        self.psi_curr.resize(solid_bars, 0.0);
        self.psi_prev.resize(solid_bars, 0.0);
        self.psi_prev2.resize(solid_bars, 0.0);
        self.dpsi_dt_prev.resize(solid_bars, 0.0);
        self.elem_geom = build_tri_elem_geoms(&self.nodes, &self.elems, self.is_tri6)?;
        self.lin_f_mag0 = None;
        self.lin_inductance = None;
        self.cache_real.invalidate_numeric();
        self.cache_ind.invalidate_numeric();
        self.epoch += 1;
        self.prepared = true;
        Ok(())
    }

    /// Assembles axisymmetric magnetic residual, optional SPD tangent (`with_tangent`), and energy
    /// functional $\Pi/(2\pi)$.
    fn assemble_magnetic(
        &self,
        u_full: &[f64],
        with_tangent: bool,
    ) -> Result<(Vec<f64>, Vec<(usize, usize, f64)>, f64), String> {
        let nf = self.dof_map.n_free;
        let mut res = vec![0.0; nf];
        for (i, &v) in self.neumann_rhs.iter().enumerate() {
            res[i] -= v;
        }
        let mut trips = if with_tangent {
            let nloc_est = if self.is_tri6 { 6 } else { 3 };
            let mut t = Vec::with_capacity(self.robin_trips.len() + self.elems.len() * nloc_est * nloc_est);
            t.extend_from_slice(&self.robin_trips);
            t
        } else {
            Vec::new()
        };
        let mut pi_mag = 0.0;

        let mut u_free = vec![0.0; nf];
        for i in 0..self.nodes.len() {
            if let Some(d) = self.dof_map.dof[i] {
                u_free[d] = u_full[i];
            }
        }
        for &(i, j, v) in &self.robin_trips {
            res[i] += v * u_free[j];
            pi_mag += 0.5 * v * u_free[i] * u_free[j];
        }
        for i in 0..nf {
            pi_mag -= self.neumann_rhs[i] * u_free[i];
        }

        let use_geom = self.elem_geom.len() == self.elems.len();
        let q3 = tri3_quad();
        let q7 = tri6_quad();
        let qpts: &[(f64, f64, f64)] = if self.is_tri6 { &q7 } else { &q3 };
        let rf = self.r_floor();

        for (ei, elem) in self.elems.iter().enumerate() {
            let prop = self.region_of(ei);
            let nloc = elem.len();
            let mut ue = [0.0; 6];
            for a in 0..nloc {
                ue[a] = u_full[elem[a]];
            }
            let mut re = [0.0; 6];
            let mut ke = [0.0; 36];

            let m_vec = if let Some(pm) = &prop.mat.pm {
                let dir = self.elem_pm_dir[ei].or(prop.pm_dir).unwrap_or([0.0, 1.0]);
                let dl = dir[0].hypot(dir[1]).max(1e-12);
                let mm = pm.magnetization(prop.temp_c);
                [mm * dir[0] / dl, mm * dir[1] / dl]
            } else {
                [0.0, 0.0]
            };
            let nu_pm = prop.mat.nu_pm();
            let sigma = prop.effective_sigma();
            let vel_z = prop.vel_z;
            let has_elem_adv = vel_z != 0.0 && sigma > 0.0;

            let mut coords = [[0.0; 2]; 6];
            if !use_geom {
                for a in 0..nloc {
                    coords[a] = self.nodes[elem[a]];
                }
            }
            let hz_elem = if has_elem_adv {
                if use_geom {
                    elem_hz(&self.elem_geom[ei].dn_c, nloc)
                } else {
                    let (_, dn_c, _, _) = eval_tri_gp(&coords[..nloc], self.is_tri6, 1.0 / 3.0, 1.0 / 3.0)?;
                    elem_hz(&dn_c, nloc)
                }
            } else {
                0.0
            };
            let n_gp = if use_geom { self.elem_geom[ei].n_gp } else { qpts.len() };
            for q in 0..n_gp {
                let (nv, dn, xq, wt) = if use_geom {
                    let g = &self.elem_geom[ei].gps[q];
                    (g.nv, g.dn, g.xq, g.wt)
                } else {
                    let (xi, eta, wq) = qpts[q];
                    let (nv, dn, xq, detj) = eval_tri_gp(&coords[..nloc], self.is_tri6, xi, eta)?;
                    (nv, dn, xq, wq * detj)
                };
                let rq = xq[0].max(rf);
                let inv_r = 1.0 / rq;
                let inv_r2 = inv_r * inv_r;

                let mut gr = 0.0;
                let mut gz = 0.0;
                for a in 0..nloc {
                    gr += dn[a][0] * ue[a];
                    gz += dn[a][1] * ue[a];
                }
                let b2 = (gr * gr + gz * gz) * inv_r2;
                let (nu, dnu, w_dens) = if let Some(np) = nu_pm {
                    (np, 0.0, 0.5 * np * b2)
                } else {
                    let (nuv, dnuv) = prop.mat.bh.eval_nu_dnu(b2);
                    (nuv, dnuv, prop.mat.bh.energy_density(b2.sqrt()))
                };
                let (adv_scale, tau_supg) = if has_elem_adv {
                    (sigma * vel_z * inv_r, eval_supg_tau(hz_elem, vel_z, sigma, nu))
                } else {
                    (0.0, 0.0)
                };
                // Energy integral divided by 2pi: \int w(|B|) r dr dz
                pi_mag += wt * rq * w_dens;
                if with_tangent {
                    for a in 0..nloc {
                        // PM RHS: M_z dN/dr - M_r dN/dz
                        let pm_rhs = m_vec[1] * dn[a][0] - m_vec[0] * dn[a][1];
                        let j_rhs = prop.j_src * nv[a];
                        let g_a = dn[a][0] * gr + dn[a][1] * gz;
                        let test_a = nv[a] + tau_supg * vel_z * dn[a][1];
                        let adv_r = adv_scale * gz * test_a;
                        re[a] += wt * ((nu * inv_r) * g_a + adv_r - pm_rhs - j_rhs);
                        pi_mag -= wt * (pm_rhs + j_rhs) * ue[a];
                        for b in 0..nloc {
                            let d_ab = inv_r
                                * (nu * (dn[a][0] * dn[b][0] + dn[a][1] * dn[b][1])
                                    + 2.0 * dnu * inv_r2 * g_a * (dn[b][0] * gr + dn[b][1] * gz))
                                + adv_scale * test_a * dn[b][1];
                            ke[a * nloc + b] += wt * d_ab;
                        }
                    }
                } else {
                    for a in 0..nloc {
                        let pm_rhs = m_vec[1] * dn[a][0] - m_vec[0] * dn[a][1];
                        let j_rhs = prop.j_src * nv[a];
                        let grad_term = (nu * inv_r) * (dn[a][0] * gr + dn[a][1] * gz);
                        let adv_r = adv_scale * gz * (nv[a] + tau_supg * vel_z * dn[a][1]);
                        re[a] += wt * (grad_term + adv_r - pm_rhs - j_rhs);
                        pi_mag -= wt * (pm_rhs + j_rhs) * ue[a];
                    }
                }
            }

            if with_tangent {
                for a in 0..nloc {
                    if let Some(da) = self.dof_map.dof[elem[a]] {
                        res[da] += re[a];
                        for b in 0..nloc {
                            if let Some(db) = self.dof_map.dof[elem[b]] {
                                trips.push((da, db, ke[a * nloc + b]));
                            }
                        }
                    }
                }
            } else {
                for a in 0..nloc {
                    if let Some(da) = self.dof_map.dof[elem[a]] {
                        res[da] += re[a];
                    }
                }
            }
        }
        Ok((res, trips, pi_mag))
    }

    pub fn solve_static(&mut self, winding_currents: &[f64]) -> Result<AxiSolution, String> {
        if !self.prepared {
            self.prepare()?;
        }
        let nf = self.dof_map.n_free;
        let mut u_free = vec![0.0; nf];
        for i in 0..self.nodes.len() {
            if let Some(d) = self.dof_map.dof[i] {
                u_free[d] = self.u_curr[i];
            }
        }

        let mut f_wind = vec![0.0; nf];
        for (wk, cw) in self.compiled_windings.iter().enumerate() {
            if self.windings[wk].solid {
                continue;
            }
            let cur = winding_currents.get(wk).copied().unwrap_or(0.0);
            for arm in &cw.arms {
                for d in 0..nf {
                    f_wind[d] += cur * arm.vec_free[d];
                }
            }
        }

        let rel_tol = self.rt_newton_tol.unwrap_or(1e-11);
        let abs_tol = if self.rt_newton_tol.is_some() { rel_tol * 1e-2 } else { 1e-13 };
        let mut static_key = mix_u64(self.epoch, 0xa1_51a7u64);
        let has_adv = self.has_advection();
        let mut reg_mix = 0u64;
        for (&rid, rp) in &self.regions {
            let mut rh = mix_u64(rid as u64, rp.temp_c.to_bits());
            rh = mix_u64(rh, rp.vel_z.to_bits());
            reg_mix ^= rh;
        }
        static_key = mix_u64(static_key, reg_mix);

        let mut iters = 0usize;
        let mut scale_ref = 1.0f64;
        let mut cached_res: Option<(Vec<f64>, f64)> = None;
        let mut chord_streak = 0usize;
        for it in 0..40 {
            iters = it + 1;
            let (res_cur, _pi_cur) = match cached_res.take() {
                Some(pair) => pair,
                None => {
                    let u_full = self.dof_map.expand(&u_free);
                    let (mut res, _, mut pi) = self.assemble_magnetic(&u_full, false)?;
                    for d in 0..nf {
                        res[d] -= f_wind[d];
                        pi -= f_wind[d] * u_free[d];
                    }
                    (res, pi)
                }
            };
            let r_norm: f64 = res_cur.iter().map(|v| v * v).sum::<f64>().sqrt();
            if it == 0 {
                scale_ref = r_norm.max(1.0);
            }
            if r_norm <= rel_tol * scale_ref || r_norm <= abs_tol {
                break;
            }

            // Chord / modified Newton factor reuse while convergence stays fast (< 0.3).
            if chord_streak < 8 && self.cache_real.has_numeric(nf, self.epoch, static_key) {
                let neg_res: Vec<f64> = res_cur.iter().map(|&v| -v).collect();
                if let Some(du) = self.cache_real.solve_cached_numeric_only(nf, self.epoch, static_key, &neg_res) {
                    let try_free: Vec<f64> = u_free.iter().zip(&du).map(|(u, d)| u + d).collect();
                    let try_full = self.dof_map.expand(&try_free);
                    let (mut r_try, _, mut pi_try) = self.assemble_magnetic(&try_full, false)?;
                    for d in 0..nf {
                        r_try[d] -= f_wind[d];
                        pi_try -= f_wind[d] * try_free[d];
                    }
                    let r_try_norm: f64 = r_try.iter().map(|v| v * v).sum::<f64>().sqrt();
                    if r_try_norm <= 0.3 * r_norm || r_try_norm <= rel_tol * scale_ref || r_try_norm <= abs_tol {
                        let step_n: f64 = du.iter().map(|d| d * d).sum::<f64>().sqrt();
                        u_free = try_free;
                        chord_streak += 1;
                        let u_n: f64 = u_free.iter().map(|v| v * v).sum::<f64>().sqrt();
                        if r_try_norm <= rel_tol * scale_ref
                            || r_try_norm <= abs_tol
                            || (step_n <= 1e-12 * (1.0 + u_n) && r_try_norm <= (rel_tol * 1e2).min(1e-3) * scale_ref)
                        {
                            break;
                        }
                        cached_res = Some((r_try, pi_try));
                        continue;
                    }
                }
            }

            let u_full = self.dof_map.expand(&u_free);
            let (mut res, trips, mut pi) = self.assemble_magnetic(&u_full, true)?;
            for d in 0..nf {
                res[d] -= f_wind[d];
                pi -= f_wind[d] * u_free[d];
            }
            let neg_res: Vec<f64> = res.iter().map(|&v| -v).collect();
            let du = self.cache_real.solve_and_cache(nf, self.epoch, &trips, &neg_res, !has_adv, static_key)?;
            let dir_deriv: f64 = res.iter().zip(&du).map(|(r, d)| r * d).sum();

            let mut alpha = 1.0;
            let mut accepted = false;
            let mut accepted_state = None;
            for _ in 0..16 {
                let try_free: Vec<f64> = u_free.iter().zip(&du).map(|(u, d)| u + alpha * d).collect();
                let try_full = self.dof_map.expand(&try_free);
                let (mut r_try, _, mut pi_try) = self.assemble_magnetic(&try_full, false)?;
                for d in 0..nf {
                    r_try[d] -= f_wind[d];
                    pi_try -= f_wind[d] * try_free[d];
                }
                let ok = if has_adv {
                    let r_try_norm: f64 = r_try.iter().map(|v| v * v).sum::<f64>().sqrt();
                    r_try_norm <= (1.0 - 1e-4 * alpha) * r_norm || r_try_norm <= abs_tol
                } else {
                    pi_try <= pi + 1e-4 * alpha * dir_deriv
                };
                if ok {
                    u_free = try_free;
                    accepted = true;
                    accepted_state = Some((r_try, pi_try));
                    break;
                }
                alpha *= 0.5;
            }
            if !accepted {
                for d in 0..nf {
                    u_free[d] += alpha * du[d];
                }
            }
            chord_streak = 0;
            let step_n: f64 = du.iter().map(|d| (alpha * d) * (alpha * d)).sum::<f64>().sqrt();
            let u_n: f64 = u_free.iter().map(|v| v * v).sum::<f64>().sqrt();
            if let Some((ref r_acc, _)) = accepted_state {
                let rn: f64 = r_acc.iter().map(|v| v * v).sum::<f64>().sqrt();
                if rn <= rel_tol * scale_ref || rn <= abs_tol {
                    break;
                }
            }
            cached_res = accepted_state;
            if step_n <= 1e-12 * (1.0 + u_n) && r_norm <= (rel_tol * 1e2).min(1e-3) * scale_ref {
                break;
            }
        }

        let u_full = self.dof_map.expand(&u_free);
        self.u_curr = u_full.clone();
        self.u_prev = u_full.clone();
        self.u_prev2 = u_full.clone();
        self.du_dt_prev.fill(0.0);
        for (wk, w) in self.windings.iter().enumerate() {
            let cur = if w.solid { 0.0 } else { winding_currents.get(wk).copied().unwrap_or(0.0) };
            self.i_curr[wk] = cur;
            self.i_prev[wk] = cur;
            self.i_prev2[wk] = cur;
            self.di_dt_prev[wk] = 0.0;
        }
        self.postprocess(&u_full, &self.i_curr.clone(), &vec![0.0; self.windings.len()], None, iters)
    }

    pub fn commit_step(&mut self, cf: Coef) {
        for i in 0..self.u_curr.len() {
            let du =
                cf.a0 * self.u_curr[i] + cf.a1 * self.u_prev[i] + cf.a2 * self.u_prev2[i] + cf.b1 * self.du_dt_prev[i];
            self.u_prev2[i] = self.u_prev[i];
            self.u_prev[i] = self.u_curr[i];
            self.du_dt_prev[i] = du;
        }
        for k in 0..self.i_curr.len() {
            let di =
                cf.a0 * self.i_curr[k] + cf.a1 * self.i_prev[k] + cf.a2 * self.i_prev2[k] + cf.b1 * self.di_dt_prev[k];
            self.i_prev2[k] = self.i_prev[k];
            self.i_prev[k] = self.i_curr[k];
            self.di_dt_prev[k] = di;
        }
        for k in 0..self.psi_curr.len() {
            let dp = cf.a0 * self.psi_curr[k]
                + cf.a1 * self.psi_prev[k]
                + cf.a2 * self.psi_prev2[k]
                + cf.b1 * self.dpsi_dt_prev[k];
            self.psi_prev2[k] = self.psi_prev[k];
            self.psi_prev[k] = self.psi_curr[k];
            self.dpsi_dt_prev[k] = dp;
        }
    }

    pub fn step_transient(&mut self, cf: Coef, excitations: &[TransientExcitation]) -> Result<AxiSolution, String> {
        if !self.prepared {
            self.prepare()?;
        }
        let nf = self.dof_map.n_free;
        let mut h_u_free = vec![0.0; nf];
        for i in 0..self.nodes.len() {
            if let Some(d) = self.dof_map.dof[i] {
                h_u_free[d] = cf.a1 * self.u_prev[i] + cf.a2 * self.u_prev2[i] + cf.b1 * self.du_dt_prev[i];
            }
        }
        let mut mh_free = vec![0.0; nf];
        for &(r, c, v) in &self.mass_trips {
            mh_free[r] += v * h_u_free[c];
        }

        let n_solid_arms: usize = self
            .windings
            .iter()
            .enumerate()
            .filter(|(_, w)| w.solid)
            .map(|(k, _)| self.compiled_windings[k].arms.len())
            .sum();
        let mut volt_idx = vec![None; self.windings.len()];
        let mut n_volt = 0usize;
        for (wk, _) in self.windings.iter().enumerate() {
            if matches!(excitations.get(wk), Some(TransientExcitation::Voltage(_))) {
                volt_idx[wk] = Some(nf + n_solid_arms + n_volt);
                n_volt += 1;
            }
        }
        let n_tot = nf + n_solid_arms + n_volt;
        let mut x = vec![0.0; n_tot];
        for i in 0..self.nodes.len() {
            if let Some(d) = self.dof_map.dof[i] {
                x[d] = self.u_curr[i];
            }
        }
        for (s, &p) in self.psi_curr.iter().enumerate() {
            x[nf + s] = p;
        }
        for (wk, vo) in volt_idx.iter().enumerate() {
            if let Some(idx) = vo {
                x[*idx] = self.i_curr[wk];
            }
        }

        let epoch = self.epoch + 10_000 + (n_volt as u64) * 100;
        let two_pi = 2.0 * PI;
        let try_spd = n_solid_arms == 0 && n_volt == 0 && !self.has_advection();
        let mut iters = 0usize;

        if self.is_linear() {
            // Linear transient fast-path: cache numeric Llt/Lu factor and static magnetic RHS f_mag0
            // keyed on (epoch, a0, exc_mode, temps) so steps k >= 1 execute a single linear RHS
            // assembly + triangular backsolve (machine-precision identical to full Newton).
            let mut lin_key = mix_u64(epoch, cf.a0.to_bits());
            let mut reg_mix = 0u64;
            for (&rid, rp) in &self.regions {
                let mut rh = mix_u64(rid as u64, rp.temp_c.to_bits());
                rh = mix_u64(rh, rp.j_src.to_bits());
                rh = mix_u64(rh, rp.effective_sigma().to_bits());
                rh = mix_u64(rh, rp.vel_z.to_bits());
                reg_mix ^= rh;
            }
            lin_key = mix_u64(lin_key, reg_mix);
            for (wk, w) in self.windings.iter().enumerate() {
                let is_v = volt_idx[wk].is_some() as u64;
                lin_key = mix_u64(lin_key, ((wk as u64) << 1) | is_v);
                if is_v != 0 {
                    lin_key = mix_u64(lin_key, w.resistance_at_temp().to_bits());
                    lin_key = mix_u64(lin_key, w.l_end.to_bits());
                }
            }

            let build_lin_rhs = |f_mag0: &[f64]| -> Vec<f64> {
                let mut rhs = vec![0.0; n_tot];
                for d in 0..nf {
                    rhs[d] = f_mag0[d] - mh_free[d];
                }
                let mut solid_cursor = 0usize;
                for (wk, w) in self.windings.iter().enumerate() {
                    let cw = &self.compiled_windings[wk];
                    let exc = excitations.get(wk).copied().unwrap_or(TransientExcitation::Current(0.0));
                    if !w.solid {
                        match exc {
                            TransientExcitation::Current(iv) => {
                                if iv != 0.0 {
                                    for arm in &cw.arms {
                                        for d in 0..nf {
                                            if arm.vec_free[d] != 0.0 {
                                                rhs[d] += iv * arm.vec_free[d];
                                            }
                                        }
                                    }
                                }
                            }
                            TransientExcitation::Voltage(v_term) => {
                                let vi = volt_idx[wk].unwrap();
                                let h_i =
                                    cf.a1 * self.i_prev[wk] + cf.a2 * self.i_prev2[wk] + cf.b1 * self.di_dt_prev[wk];
                                let mut h_flux = 0.0;
                                for arm in &cw.arms {
                                    for d in 0..nf {
                                        if arm.vec_free[d] != 0.0 {
                                            h_flux += two_pi * arm.vec_free[d] * h_u_free[d];
                                        }
                                    }
                                }
                                rhs[vi] = v_term - w.l_end * h_i - h_flux;
                            }
                        }
                    } else {
                        for arm in &cw.arms {
                            let s_idx = nf + solid_cursor;
                            solid_cursor += 1;
                            let mut h_dot = 0.0;
                            for d in 0..nf {
                                if arm.vec_free[d] != 0.0 {
                                    h_dot += arm.vec_free[d] * h_u_free[d];
                                }
                            }
                            rhs[s_idx] = arm.polarity * h_dot
                                + match exc {
                                    TransientExcitation::Current(iv) => iv,
                                    TransientExcitation::Voltage(_) => 0.0,
                                };
                        }
                        if let TransientExcitation::Voltage(v_term) = exc {
                            let vi = volt_idx[wk].unwrap();
                            let h_i = cf.a1 * self.i_prev[wk] + cf.a2 * self.i_prev2[wk] + cf.b1 * self.di_dt_prev[wk];
                            rhs[vi] = v_term - w.l_end * h_i;
                        }
                    }
                }
                rhs
            };

            let cache_hit = self.cache_real.has_numeric(n_tot, epoch, lin_key)
                && self.lin_f_mag0.as_ref().is_some_and(|(k, v)| *k == lin_key && v.len() == nf);
            if cache_hit {
                let rhs = build_lin_rhs(&self.lin_f_mag0.as_ref().unwrap().1);
                x = self
                    .cache_real
                    .solve_cached_numeric_only(n_tot, epoch, lin_key, &rhs)
                    .expect("cached numeric factor verified");
            } else {
                let zero_full = self.dof_map.expand(&vec![0.0; nf]);
                let (res_mag0, mut trips, _) = self.assemble_magnetic(&zero_full, true)?;
                let f_mag0: Vec<f64> = res_mag0.into_iter().map(|v| -v).collect();
                for &(r, c, v) in &self.mass_trips {
                    trips.push((r, c, cf.a0 * v));
                }
                let mut solid_cursor = 0usize;
                for (wk, w) in self.windings.iter().enumerate() {
                    let cw = &self.compiled_windings[wk];
                    let exc = excitations.get(wk).copied().unwrap_or(TransientExcitation::Current(0.0));
                    if !w.solid {
                        if let Some(vi) = volt_idx[wk] {
                            for arm in &cw.arms {
                                for d in 0..nf {
                                    if arm.vec_free[d] != 0.0 {
                                        trips.push((d, vi, -arm.vec_free[d]));
                                        trips.push((vi, d, cf.a0 * two_pi * arm.vec_free[d]));
                                    }
                                }
                            }
                            let r_t = w.resistance_at_temp();
                            trips.push((vi, vi, r_t + cf.a0 * w.l_end));
                        }
                    } else {
                        for arm in &cw.arms {
                            let s_idx = nf + solid_cursor;
                            solid_cursor += 1;
                            for d in 0..nf {
                                if arm.vec_free[d] != 0.0 {
                                    let coef_arm = arm.polarity * arm.vec_free[d];
                                    trips.push((d, s_idx, -coef_arm));
                                    trips.push((s_idx, d, -cf.a0 * coef_arm));
                                }
                            }
                            trips.push((s_idx, s_idx, arm.g_arm));
                            if let Some(vi) = volt_idx[wk] {
                                trips.push((s_idx, vi, -1.0));
                            }
                        }
                        if matches!(exc, TransientExcitation::Voltage(_)) {
                            let vi = volt_idx[wk].unwrap();
                            let r_end = w.resistance_at_temp();
                            trips.push((vi, vi, r_end + cf.a0 * w.l_end));
                            let base = nf + solid_cursor - cw.arms.len();
                            for m in 0..cw.arms.len() {
                                trips.push((vi, base + m, two_pi));
                            }
                        }
                    }
                }
                let rhs = build_lin_rhs(&f_mag0);
                x = self.cache_real.solve_and_cache(n_tot, epoch, &trips, &rhs, try_spd, lin_key)?;
                self.lin_f_mag0 = Some((lin_key, f_mag0));
            }
            iters = 1;
        } else {
            let rel_tol = self.rt_newton_tol.unwrap_or(1e-11);
            let abs_tol = if self.rt_newton_tol.is_some() { rel_tol * 1e-2 } else { 1e-13 };
            let mut tr_key = mix_u64(epoch, cf.a0.to_bits());
            let mut reg_mix = 0u64;
            for (&rid, rp) in &self.regions {
                let mut rh = mix_u64(rid as u64, rp.temp_c.to_bits());
                rh = mix_u64(rh, rp.effective_sigma().to_bits());
                rh = mix_u64(rh, rp.vel_z.to_bits());
                reg_mix ^= rh;
            }
            tr_key = mix_u64(tr_key, reg_mix);
            for (wk, w) in self.windings.iter().enumerate() {
                let is_v = volt_idx[wk].is_some() as u64;
                tr_key = mix_u64(tr_key, ((wk as u64) << 1) | is_v);
                if is_v != 0 {
                    tr_key = mix_u64(tr_key, w.resistance_at_temp().to_bits());
                    tr_key = mix_u64(tr_key, w.l_end.to_bits());
                }
            }

            let mut scale_ref = 1.0f64;
            let mut cached_res: Option<Vec<f64>> = None;
            let mut chord_streak = 0usize;
            for it in 0..40 {
                iters = it + 1;
                let res_cur = match cached_res.take() {
                    Some(r) => r,
                    None => {
                        self.eval_transient_sys(&x, cf, excitations, &volt_idx, &h_u_free, &mh_free, n_tot, false)?.0
                    }
                };
                let r2_cur: f64 = res_cur.iter().map(|v| v * v).sum();
                let r_norm = r2_cur.sqrt();
                if it == 0 {
                    scale_ref = r_norm.max(1.0);
                }
                if r_norm <= rel_tol * scale_ref || r_norm <= abs_tol {
                    break;
                }

                // Modified / chord Newton: reuse cached factor across iterations and steps while rapid (< 0.3).
                if chord_streak < 8 && self.cache_real.has_numeric(n_tot, epoch, tr_key) {
                    let neg_res: Vec<f64> = res_cur.iter().map(|&v| -v).collect();
                    if let Some(dx) = self.cache_real.solve_cached_numeric_only(n_tot, epoch, tr_key, &neg_res) {
                        let x_try: Vec<f64> = x.iter().zip(&dx).map(|(xi, di)| xi + di).collect();
                        let (r_try, _) = self.eval_transient_sys(
                            &x_try,
                            cf,
                            excitations,
                            &volt_idx,
                            &h_u_free,
                            &mh_free,
                            n_tot,
                            false,
                        )?;
                        let r_try_norm: f64 = r_try.iter().map(|v| v * v).sum::<f64>().sqrt();
                        if r_try_norm <= 0.3 * r_norm || r_try_norm <= rel_tol * scale_ref || r_try_norm <= abs_tol {
                            let step_n: f64 = dx.iter().map(|d| d * d).sum::<f64>().sqrt();
                            x = x_try;
                            chord_streak += 1;
                            if r_try_norm <= rel_tol * scale_ref
                                || r_try_norm <= abs_tol
                                || (step_n <= 1e-12 * (1.0 + x.iter().map(|v| v * v).sum::<f64>().sqrt())
                                    && r_try_norm <= (rel_tol * 1e2).min(1e-3) * scale_ref)
                            {
                                break;
                            }
                            cached_res = Some(r_try);
                            continue;
                        }
                    }
                }

                let (res, trips) =
                    self.eval_transient_sys(&x, cf, excitations, &volt_idx, &h_u_free, &mh_free, n_tot, true)?;
                let r2: f64 = res.iter().map(|v| v * v).sum();
                let r_norm = r2.sqrt();
                let neg_res: Vec<f64> = res.iter().map(|&v| -v).collect();
                let dx = self.cache_real.solve_and_cache(n_tot, epoch, &trips, &neg_res, try_spd, tr_key)?;
                let mut alpha = 1.0;
                let mut accepted = false;
                let mut accepted_r = None;
                for _ in 0..14 {
                    let x_try: Vec<f64> = x.iter().zip(&dx).map(|(xi, di)| xi + alpha * di).collect();
                    let (r_try, _) =
                        self.eval_transient_sys(&x_try, cf, excitations, &volt_idx, &h_u_free, &mh_free, n_tot, false)?;
                    let r2_try: f64 = r_try.iter().map(|v| v * v).sum();
                    if r2_try <= (1.0 - 1e-4 * alpha) * r2 || r2_try.sqrt() <= abs_tol.max(1e-12) {
                        x = x_try;
                        accepted = true;
                        accepted_r = Some(r_try);
                        break;
                    }
                    alpha *= 0.5;
                }
                if !accepted {
                    for k in 0..n_tot {
                        x[k] += alpha * dx[k];
                    }
                }
                chord_streak = 0;
                let step_n: f64 = dx.iter().map(|d| (alpha * d) * (alpha * d)).sum::<f64>().sqrt();
                if let Some(ref r_acc) = accepted_r {
                    let rn: f64 = r_acc.iter().map(|v| v * v).sum::<f64>().sqrt();
                    if rn <= rel_tol * scale_ref || rn <= abs_tol {
                        break;
                    }
                }
                cached_res = accepted_r;
                if step_n <= 1e-12 * (1.0 + x.iter().map(|v| v * v).sum::<f64>().sqrt())
                    && r_norm <= (rel_tol * 1e2).min(1e-3) * scale_ref
                {
                    break;
                }
            }
        }

        let u_full = self.dof_map.expand(&x[..nf]);
        self.u_curr = u_full.clone();
        let mut s_cur = 0usize;
        let mut w_cur = vec![0.0; self.windings.len()];
        let mut w_volt = vec![0.0; self.windings.len()];
        for (wk, w) in self.windings.iter().enumerate() {
            let exc = excitations.get(wk).copied().unwrap_or(TransientExcitation::Current(0.0));
            let cur = match exc {
                TransientExcitation::Current(iv) => iv,
                TransientExcitation::Voltage(_) => x[volt_idx[wk].unwrap()],
            };
            self.i_curr[wk] = cur;
            w_cur[wk] = cur;
            let cw = &self.compiled_windings[wk];
            if w.solid {
                let mut sum_psi = 0.0;
                for _ in &cw.arms {
                    let p = x[nf + s_cur];
                    self.psi_curr[s_cur] = p;
                    sum_psi += p;
                    s_cur += 1;
                }
                let r_end = w.resistance_at_temp();
                let h_i = cf.a1 * self.i_prev[wk] + cf.a2 * self.i_prev2[wk] + cf.b1 * self.di_dt_prev[wk];
                w_volt[wk] = match exc {
                    TransientExcitation::Voltage(v) => v,
                    TransientExcitation::Current(_) => r_end * cur + w.l_end * (cf.a0 * cur + h_i) + two_pi * sum_psi,
                };
            } else {
                let r_t = w.resistance_at_temp();
                let h_i = cf.a1 * self.i_prev[wk] + cf.a2 * self.i_prev2[wk] + cf.b1 * self.di_dt_prev[wk];
                let mut dpsi_dt = 0.0;
                for arm in &cw.arms {
                    for i in 0..self.nodes.len() {
                        let du = cf.a0 * u_full[i]
                            + cf.a1 * self.u_prev[i]
                            + cf.a2 * self.u_prev2[i]
                            + cf.b1 * self.du_dt_prev[i];
                        dpsi_dt += two_pi * arm.vec_full[i] * du;
                    }
                }
                w_volt[wk] = match exc {
                    TransientExcitation::Voltage(v) => v,
                    TransientExcitation::Current(_) => r_t * cur + w.l_end * (cf.a0 * cur + h_i) + dpsi_dt,
                };
            }
        }
        self.postprocess(&u_full, &w_cur, &w_volt, Some(cf), iters)
    }

    fn eval_transient_sys(
        &self,
        x_cur: &[f64],
        cf: Coef,
        excitations: &[TransientExcitation],
        volt_idx: &[Option<usize>],
        h_u_free: &[f64],
        mh_free: &[f64],
        n_tot: usize,
        with_tangent: bool,
    ) -> Result<(Vec<f64>, Vec<(usize, usize, f64)>), String> {
        let nf = self.dof_map.n_free;
        let two_pi = 2.0 * PI;
        let u_free_cur = &x_cur[..nf];
        let u_full = self.dof_map.expand(u_free_cur);
        let (mut res_mag, mut trips, _) = self.assemble_magnetic(&u_full, with_tangent)?;
        res_mag.resize(n_tot, 0.0);

        for &(r, c, v) in &self.mass_trips {
            res_mag[r] += cf.a0 * v * u_free_cur[c];
            if with_tangent {
                trips.push((r, c, cf.a0 * v));
            }
        }
        for d in 0..nf {
            res_mag[d] += mh_free[d];
        }

        let mut solid_cursor = 0usize;
        for (wk, w) in self.windings.iter().enumerate() {
            let cw = &self.compiled_windings[wk];
            let exc = excitations.get(wk).copied().unwrap_or(TransientExcitation::Current(0.0));
            let cur = match exc {
                TransientExcitation::Current(iv) => iv,
                TransientExcitation::Voltage(_) => x_cur[volt_idx[wk].unwrap()],
            };
            if !w.solid {
                for arm in &cw.arms {
                    for d in 0..nf {
                        if arm.vec_free[d] != 0.0 {
                            res_mag[d] -= cur * arm.vec_free[d];
                            if with_tangent && let Some(vi) = volt_idx[wk] {
                                trips.push((d, vi, -arm.vec_free[d]));
                            }
                        }
                    }
                }
                if let TransientExcitation::Voltage(v_term) = exc {
                    let vi = volt_idx[wk].unwrap();
                    let r_t = w.resistance_at_temp();
                    let h_i = cf.a1 * self.i_prev[wk] + cf.a2 * self.i_prev2[wk] + cf.b1 * self.di_dt_prev[wk];
                    let di_dt = cf.a0 * cur + h_i;
                    let mut dpsi_dt = 0.0;
                    for arm in &cw.arms {
                        for d in 0..nf {
                            if arm.vec_free[d] != 0.0 {
                                let du = cf.a0 * u_free_cur[d] + h_u_free[d];
                                dpsi_dt += two_pi * arm.vec_free[d] * du;
                                if with_tangent {
                                    trips.push((vi, d, cf.a0 * two_pi * arm.vec_free[d]));
                                }
                            }
                        }
                    }
                    res_mag[vi] = r_t * cur + w.l_end * di_dt + dpsi_dt - v_term;
                    if with_tangent {
                        trips.push((vi, vi, r_t + cf.a0 * w.l_end));
                    }
                }
            } else {
                let mut sum_psi = 0.0;
                for arm in &cw.arms {
                    let s_idx = nf + solid_cursor;
                    solid_cursor += 1;
                    let psi_arm = x_cur[s_idx];
                    sum_psi += psi_arm;
                    for d in 0..nf {
                        if arm.vec_free[d] != 0.0 {
                            let coef_arm = arm.polarity * arm.vec_free[d];
                            res_mag[d] -= coef_arm * psi_arm;
                            if with_tangent {
                                trips.push((d, s_idx, -coef_arm));
                            }
                        }
                    }
                    let mut du_dot_d = 0.0;
                    for d in 0..nf {
                        if arm.vec_free[d] != 0.0 {
                            du_dot_d += arm.vec_free[d] * (cf.a0 * u_free_cur[d] + h_u_free[d]);
                            if with_tangent {
                                trips.push((s_idx, d, -cf.a0 * arm.polarity * arm.vec_free[d]));
                            }
                        }
                    }
                    res_mag[s_idx] = -arm.polarity * du_dot_d + arm.g_arm * psi_arm - cur;
                    if with_tangent {
                        trips.push((s_idx, s_idx, arm.g_arm));
                        if let Some(vi) = volt_idx[wk] {
                            trips.push((s_idx, vi, -1.0));
                        }
                    }
                }
                if let TransientExcitation::Voltage(v_term) = exc {
                    let vi = volt_idx[wk].unwrap();
                    let r_end = w.resistance_at_temp();
                    let h_i = cf.a1 * self.i_prev[wk] + cf.a2 * self.i_prev2[wk] + cf.b1 * self.di_dt_prev[wk];
                    let di_dt = cf.a0 * cur + h_i;
                    res_mag[vi] = r_end * cur + w.l_end * di_dt + two_pi * sum_psi - v_term;
                    if with_tangent {
                        trips.push((vi, vi, r_end + cf.a0 * w.l_end));
                        let base = nf + solid_cursor - cw.arms.len();
                        for m in 0..cw.arms.len() {
                            trips.push((vi, base + m, two_pi));
                        }
                    }
                }
            }
        }
        Ok((res_mag, trips))
    }

    pub fn solve_harmonic(
        &mut self,
        omega: f64,
        excitations: &[HarmonicExcitation],
        nonlinear_iters: usize,
    ) -> Result<AxiHarmonicSolution, String> {
        if !self.prepared {
            self.prepare()?;
        }
        let nf = self.dof_map.n_free;
        let n_solid_arms: usize = self
            .windings
            .iter()
            .enumerate()
            .filter(|(_, w)| w.solid)
            .map(|(k, _)| self.compiled_windings[k].arms.len())
            .sum();
        let mut volt_idx = vec![None; self.windings.len()];
        let mut n_volt = 0usize;
        for (wk, _) in self.windings.iter().enumerate() {
            if matches!(excitations.get(wk), Some(HarmonicExcitation::Voltage(_))) {
                volt_idx[wk] = Some(nf + n_solid_arms + n_volt);
                n_volt += 1;
            }
        }
        let n_tot = nf + n_solid_arms + n_volt;
        let epoch = self.epoch + 20_000 + (n_volt as u64) * 100;
        let two_pi = 2.0 * PI;
        let rf = self.r_floor();

        let q3 = tri3_quad();
        let q7 = tri6_quad();
        let qpts: &[(f64, f64, f64)] = if self.is_tri6 { &q7 } else { &q3 };

        let n_picard = nonlinear_iters.max(1);
        let mut elem_nu: Vec<f64> = (0..self.elems.len())
            .map(|ei| {
                let p = self.region_of(ei);
                if let Some(np) = p.mat.nu_pm() { np } else { p.mat.bh.eval_nu_dnu(0.0).0 }
            })
            .collect();

        let mut x_sol = vec![C64::new(0.0, 0.0); n_tot];
        for pic_it in 0..n_picard {
            let mut trips: Vec<(usize, usize, C64)> = Vec::new();
            let mut rhs = vec![C64::new(0.0, 0.0); n_tot];

            for (ei, elem) in self.elems.iter().enumerate() {
                let prop = self.region_of(ei);
                let nu_e = elem_nu[ei];
                let nu_c = prop.mat.complex_reluctivity_from_nu(nu_e);
                let j_src = prop.j_src;
                let sigma = prop.effective_sigma();
                let vel_z = prop.vel_z;
                let has_elem_adv = vel_z != 0.0 && sigma > 0.0;
                let coords: Vec<[f64; 2]> = elem.iter().map(|&k| self.nodes[k]).collect();
                let nloc = elem.len();
                let tau_supg = if has_elem_adv {
                    let (_, dn_c, _, _) = eval_tri_gp(&coords, self.is_tri6, 1.0 / 3.0, 1.0 / 3.0)?;
                    eval_supg_tau(elem_hz(&dn_c, nloc), vel_z, sigma, nu_e)
                } else {
                    0.0
                };
                for &(xi, eta, wq) in qpts {
                    let (nv, dn, xq, detj) = eval_tri_gp(&coords, self.is_tri6, xi, eta)?;
                    let rq = xq[0].max(rf);
                    let wt = wq * detj;
                    let k_scale = nu_c * (wt / rq);
                    let adv_scale = if has_elem_adv { wt * sigma * vel_z / rq } else { 0.0 };
                    for a in 0..nloc {
                        if let Some(da) = self.dof_map.dof[elem[a]] {
                            if j_src != 0.0 {
                                rhs[da] += C64::new(wt * j_src * nv[a], 0.0);
                            }
                            let test_a = nv[a] + tau_supg * vel_z * dn[a][1];
                            for b in 0..nloc {
                                let k_ab = k_scale * (dn[a][0] * dn[b][0] + dn[a][1] * dn[b][1])
                                    + C64::new(adv_scale * test_a * dn[b][1], 0.0);
                                if let Some(db) = self.dof_map.dof[elem[b]] {
                                    trips.push((da, db, k_ab));
                                } else {
                                    rhs[da] -= k_ab * self.dof_map.fixed_val[elem[b]];
                                }
                            }
                        }
                    }
                }
            }
            for &(r, c, v) in &self.robin_trips {
                trips.push((r, c, C64::new(v, 0.0)));
            }
            for (d, &v) in self.neumann_rhs.iter().enumerate() {
                rhs[d] += C64::new(v, 0.0);
            }
            for &(r, c, v) in &self.mass_trips {
                trips.push((r, c, C64::new(0.0, omega * v)));
            }

            let mut s_cur = 0usize;
            for (wk, w) in self.windings.iter().enumerate() {
                let cw = &self.compiled_windings[wk];
                let exc = excitations.get(wk).copied().unwrap_or(HarmonicExcitation::Current(C64::new(0.0, 0.0)));
                if !w.solid {
                    for arm in &cw.arms {
                        match exc {
                            HarmonicExcitation::Current(i_ac) => {
                                for d in 0..nf {
                                    if arm.vec_free[d] != 0.0 {
                                        rhs[d] += i_ac * arm.vec_free[d];
                                    }
                                }
                            }
                            HarmonicExcitation::Voltage(_) => {
                                let vi = volt_idx[wk].unwrap();
                                for d in 0..nf {
                                    if arm.vec_free[d] != 0.0 {
                                        trips.push((d, vi, C64::new(-arm.vec_free[d], 0.0)));
                                        trips.push((vi, d, C64::new(0.0, omega * two_pi * arm.vec_free[d])));
                                    }
                                }
                            }
                        }
                    }
                    if let HarmonicExcitation::Voltage(v_ac) = exc {
                        let vi = volt_idx[wk].unwrap();
                        let r_t = w.resistance_at_temp();
                        trips.push((vi, vi, C64::new(r_t, omega * w.l_end)));
                        rhs[vi] = v_ac;
                    }
                } else {
                    for arm in &cw.arms {
                        let s_idx = nf + s_cur;
                        s_cur += 1;
                        for d in 0..nf {
                            if arm.vec_free[d] != 0.0 {
                                let coef = arm.polarity * arm.vec_free[d];
                                trips.push((d, s_idx, C64::new(-coef, 0.0)));
                                trips.push((s_idx, d, C64::new(0.0, -omega * coef)));
                            }
                        }
                        trips.push((s_idx, s_idx, C64::new(arm.g_arm, 0.0)));
                        match exc {
                            HarmonicExcitation::Current(i_ac) => {
                                rhs[s_idx] = i_ac;
                            }
                            HarmonicExcitation::Voltage(_) => {
                                trips.push((s_idx, volt_idx[wk].unwrap(), C64::new(-1.0, 0.0)));
                            }
                        }
                    }
                    if let HarmonicExcitation::Voltage(v_ac) = exc {
                        let vi = volt_idx[wk].unwrap();
                        let r_end = w.resistance_at_temp();
                        trips.push((vi, vi, C64::new(r_end, omega * w.l_end)));
                        let base = nf + s_cur - cw.arms.len();
                        for m in 0..cw.arms.len() {
                            trips.push((vi, base + m, C64::new(two_pi, 0.0)));
                        }
                        rhs[vi] = v_ac;
                    }
                }
            }

            x_sol = self.cache_cplx.solve(n_tot, epoch, &trips, &rhs)?;
            if pic_it + 1 >= n_picard {
                break;
            }
            let u_full = self.dof_map.expand_complex(&x_sol[..nf]);
            let mut max_rel_chg = 0.0f64;
            for (ei, elem) in self.elems.iter().enumerate() {
                let prop = self.region_of(ei);
                if prop.mat.bh.is_linear() || prop.mat.pm.is_some() {
                    continue;
                }
                let coords: Vec<[f64; 2]> = elem.iter().map(|&k| self.nodes[k]).collect();
                let (_, dn, xq, _) = eval_tri_gp(&coords, self.is_tri6, 1.0 / 3.0, 1.0 / 3.0)?;
                let rq = xq[0].max(rf);
                let mut gr = C64::new(0.0, 0.0);
                let mut gz = C64::new(0.0, 0.0);
                for (a, &na) in elem.iter().enumerate() {
                    gr += u_full[na] * dn[a][0];
                    gz += u_full[na] * dn[a][1];
                }
                let b_pk2 = (gr.norm_sqr() + gz.norm_sqr()) / (rq * rq);
                let mut nu_eff = 0.0;
                for m in 0..6 {
                    let th = (m as f64 + 0.5) * (PI / 12.0);
                    let s2 = th.sin().powi(2);
                    let nu_t = prop.mat.bh.eval_nu_dnu(b_pk2 * s2).0;
                    nu_eff += (2.0 / 6.0) * nu_t * s2;
                }
                let nu_new = 0.7 * nu_eff + 0.3 * elem_nu[ei];
                max_rel_chg = max_rel_chg.max((nu_new - elem_nu[ei]).abs() / nu_new.max(1e-12));
                elem_nu[ei] = nu_new;
            }
            if max_rel_chg < 1e-4 {
                break;
            }
        }

        let u = self.dof_map.expand_complex(&x_sol[..nf]);
        let solid_psi_arm: Vec<C64> = (0..n_solid_arms).map(|s| x_sol[nf + s]).collect();
        let mut reg_psi: HashMap<u32, C64> = HashMap::new();
        let mut s_cur = 0usize;
        for (wk, w) in self.windings.iter().enumerate() {
            if w.solid {
                for arm in &self.compiled_windings[wk].arms {
                    reg_psi.insert(arm.region, solid_psi_arm[s_cur] * arm.polarity);
                    s_cur += 1;
                }
            }
        }

        let ne = self.elems.len();
        let mut elem_b = Vec::with_capacity(ne);
        let mut elem_h = Vec::with_capacity(ne);
        let mut elem_jphi = Vec::with_capacity(ne);
        let mut elem_eddy_loss = Vec::with_capacity(ne);
        let mut elem_hyst_loss = Vec::with_capacity(ne);
        let mut max_b = 0.0f64;
        let mut total_eddy_loss = 0.0;
        let mut total_hyst_loss = 0.0;

        for (ei, elem) in self.elems.iter().enumerate() {
            let prop = self.region_of(ei);
            let rid = self.mesh.elem_region_of(ei);
            let sigma = prop.effective_sigma();
            let vel_z = prop.vel_z;
            let nu_e = elem_nu[ei];
            let nu_c = prop.mat.complex_reluctivity_from_nu(nu_e);
            let coords: Vec<[f64; 2]> = elem.iter().map(|&k| self.nodes[k]).collect();
            let (nv_c, dn, xq_c, _) = eval_tri_gp(&coords, self.is_tri6, 1.0 / 3.0, 1.0 / 3.0)?;
            let rc = xq_c[0].max(rf);
            let mut gr = C64::new(0.0, 0.0);
            let mut gz = C64::new(0.0, 0.0);
            let mut uc = C64::new(0.0, 0.0);
            for (a, &na) in elem.iter().enumerate() {
                gr += u[na] * dn[a][0];
                gz += u[na] * dn[a][1];
                uc += u[na] * nv_c[a];
            }
            let br = -gz / rc;
            let bz = gr / rc;
            max_b = max_b.max((br.norm_sqr() + bz.norm_sqr()).sqrt());
            elem_b.push([br, bz]);
            elem_h.push([br * nu_c, bz * nu_c]);

            let psi_r = reg_psi.get(&rid).copied().unwrap_or(C64::new(0.0, 0.0));
            let jphi_c = C64::new(prop.j_src, 0.0)
                + (C64::new(0.0, -omega) * uc - gz * vel_z + psi_r) * (sigma / rc);
            elem_jphi.push(jphi_c);

            let mut p_elem = 0.0;
            let mut p_hyst = 0.0;
            let mut vol_e = 0.0;
            for &(xi, eta, wq) in qpts {
                let (nv, dn_q, xq, detj) = eval_tri_gp(&coords, self.is_tri6, xi, eta)?;
                let rq = xq[0].max(rf);
                let mut uq = C64::new(0.0, 0.0);
                let mut gr_q = C64::new(0.0, 0.0);
                let mut gz_q = C64::new(0.0, 0.0);
                for (a, &na) in elem.iter().enumerate() {
                    uq += u[na] * nv[a];
                    gr_q += u[na] * dn_q[a][0];
                    gz_q += u[na] * dn_q[a][1];
                }
                let e_phi = (C64::new(0.0, -omega) * uq - gz_q * vel_z + psi_r) / rq;
                let dv = wq * detj * two_pi * rq;
                vol_e += dv;
                p_elem += dv * 0.5 * sigma * e_phi.norm_sqr();
                if nu_c.im > 0.0 {
                    let b2_q = (gr_q.norm_sqr() + gz_q.norm_sqr()) / (rq * rq);
                    p_hyst += dv * 0.5 * omega * nu_c.im * b2_q;
                }
            }
            let dens = if vol_e > 0.0 { p_elem / vol_e } else { 0.0 };
            let hyst_dens = if vol_e > 0.0 { p_hyst / vol_e } else { 0.0 };
            elem_eddy_loss.push(dens);
            elem_hyst_loss.push(hyst_dens);
            total_eddy_loss += p_elem;
            total_hyst_loss += p_hyst;
        }

        let mut winding_currents = Vec::with_capacity(self.windings.len());
        let mut winding_voltages = Vec::with_capacity(self.windings.len());
        let mut winding_flux_linkage = Vec::with_capacity(self.windings.len());
        let mut s_idx = 0usize;
        for (wk, w) in self.windings.iter().enumerate() {
            let cw = &self.compiled_windings[wk];
            let exc = excitations.get(wk).copied().unwrap_or(HarmonicExcitation::Current(C64::new(0.0, 0.0)));
            let cur = match exc {
                HarmonicExcitation::Current(i_ac) => i_ac,
                HarmonicExcitation::Voltage(_) => x_sol[volt_idx[wk].unwrap()],
            };
            winding_currents.push(cur);
            let mut psi_link = C64::new(0.0, 0.0);
            if !w.solid {
                for arm in &cw.arms {
                    for (i, &c) in arm.vec_full.iter().enumerate() {
                        psi_link += u[i] * (two_pi * c);
                    }
                }
                let r_t = w.resistance_at_temp();
                let v = match exc {
                    HarmonicExcitation::Voltage(va) => va,
                    HarmonicExcitation::Current(_) => {
                        cur * C64::new(r_t, omega * w.l_end) + C64::new(0.0, omega) * psi_link
                    }
                };
                winding_voltages.push(v);
            } else {
                let mut sum_psi = C64::new(0.0, 0.0);
                for _ in &cw.arms {
                    sum_psi += solid_psi_arm[s_idx];
                    s_idx += 1;
                }
                let r_end = w.resistance_at_temp();
                let v = match exc {
                    HarmonicExcitation::Voltage(va) => va,
                    HarmonicExcitation::Current(_) => cur * C64::new(r_end, omega * w.l_end) + sum_psi * two_pi,
                };
                winding_voltages.push(v);
            }
            winding_flux_linkage.push(psi_link);
        }

        Ok(AxiHarmonicSolution {
            omega,
            u,
            elem_b,
            elem_h,
            elem_jphi,
            elem_eddy_loss,
            elem_hyst_loss,
            max_b,
            total_eddy_loss,
            total_hyst_loss,
            winding_currents,
            winding_voltages,
            winding_flux_linkage,
        })
    }

    /// Solves a time-harmonic axisymmetric frequency sweep across `(omegas[k], excitations[k])`,
    /// reusing symbolic complex sparse LU factorizations across workers bounded by
    /// `performance_cores().min(thread_budget())` and available memory, using strictly `Par::Seq`
    /// inside each worker to prevent nested Rayon contention.
    pub fn solve_harmonic_sweep(
        &mut self,
        omegas: &[f64],
        excitations_per_freq: &[Vec<HarmonicExcitation>],
        nonlinear_iters: usize,
    ) -> Result<Vec<AxiHarmonicSolution>, String> {
        if omegas.len() != excitations_per_freq.len() {
            return Err("solve_harmonic_sweep: omegas and excitations lengths differ".into());
        }
        if !self.prepared {
            self.prepare()?;
        }
        let n = omegas.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let est_bytes = self.dof_map.n_free.saturating_mul(2048).max(4 * 1024 * 1024);
        let n_workers = sweep_worker_count(n, est_bytes);
        if n_workers <= 1 {
            let mut out = Vec::with_capacity(n);
            for k in 0..n {
                out.push(self.solve_harmonic(omegas[k], &excitations_per_freq[k], nonlinear_iters)?);
            }
            return Ok(out);
        }
        let chunk = n.div_ceil(n_workers);
        let base_model = &*self;
        let per_chunk: Vec<Result<Vec<(usize, AxiHarmonicSolution)>, String>> =
            crate::exec::run_with_threads(n_workers, || {
                (0..n_workers)
                    .into_par_iter()
                    .map(|w| {
                        crate::exec::with_thread_budget(Some(1), || {
                            let start = w * chunk;
                            let end = ((w + 1) * chunk).min(n);
                            if start >= end {
                                return Ok(Vec::new());
                            }
                            let mut local = base_model.clone();
                            let mut res = Vec::with_capacity(end - start);
                            for k in start..end {
                                let sol = local.solve_harmonic(omegas[k], &excitations_per_freq[k], nonlinear_iters)?;
                                res.push((k, sol));
                            }
                            Ok(res)
                        })
                    })
                    .collect()
            });
        let mut ordered: Vec<Option<AxiHarmonicSolution>> = vec![None; n];
        for chunk_res in per_chunk {
            for (k, sol) in chunk_res? {
                ordered[k] = Some(sol);
            }
        }
        Ok(ordered.into_iter().map(|s| s.unwrap()).collect())
    }

    fn postprocess(
        &self,
        u: &[f64],
        w_cur: &[f64],
        w_volt: &[f64],
        cf: Option<Coef>,
        iters: usize,
    ) -> Result<AxiSolution, String> {
        let q3 = tri3_quad();
        let q7 = tri6_quad();
        let qpts: &[(f64, f64, f64)] = if self.is_tri6 { &q7 } else { &q3 };
        let two_pi = 2.0 * PI;
        let rf = self.r_floor();

        let mut reg_j_extra: HashMap<u32, f64> = HashMap::new();
        for (wk, w) in self.windings.iter().enumerate() {
            if !w.solid {
                let cur = w_cur.get(wk).copied().unwrap_or(0.0);
                for arm in &self.compiled_windings[wk].arms {
                    *reg_j_extra.entry(arm.region).or_insert(0.0) += arm.polarity * w.turns * cur / arm.area;
                }
            }
        }
        let mut reg_psi_solid: HashMap<u32, f64> = HashMap::new();
        let mut s_cur = 0usize;
        for (wk, w) in self.windings.iter().enumerate() {
            if w.solid {
                for arm in &self.compiled_windings[wk].arms {
                    let p = self.psi_curr.get(s_cur).copied().unwrap_or(0.0);
                    reg_psi_solid.insert(arm.region, arm.polarity * p);
                    s_cur += 1;
                }
            }
        }

        let ne = self.elems.len();
        let mut elem_b = Vec::with_capacity(ne);
        let mut elem_h = Vec::with_capacity(ne);
        let mut elem_jphi = Vec::with_capacity(ne);
        let mut elem_eddy_loss = Vec::with_capacity(ne);
        let mut elem_demag_margin_pct = Vec::with_capacity(ne);
        let mut max_b = 0.0f64;
        let mut total_energy = 0.0;
        let mut total_coenergy = 0.0;
        let mut total_eddy_loss = 0.0;
        let mut pm_min_margin = f64::INFINITY;
        let mut pm_demag = false;

        let use_geom = self.elem_geom.len() == self.elems.len();
        for (ei, elem) in self.elems.iter().enumerate() {
            let prop = self.region_of(ei);
            let rid = self.mesh.elem_region_of(ei);
            let sigma = prop.effective_sigma();
            let nloc = elem.len();
            let mut coords = [[0.0; 2]; 6];
            if !use_geom {
                for a in 0..nloc {
                    coords[a] = self.nodes[elem[a]];
                }
            }
            let (nv_c, dn, xq_c) = if use_geom {
                let g = &self.elem_geom[ei];
                (g.nv_c, g.dn_c, g.xq_c)
            } else {
                let (nv_c, dn, xq_c, _) = eval_tri_gp(&coords[..nloc], self.is_tri6, 1.0 / 3.0, 1.0 / 3.0)?;
                (nv_c, dn, xq_c)
            };
            let rc = xq_c[0].max(rf);
            let mut gr = 0.0;
            let mut gz = 0.0;
            let mut du_c = 0.0;
            for (a, &na) in elem.iter().enumerate() {
                gr += dn[a][0] * u[na];
                gz += dn[a][1] * u[na];
                if let Some(coef) = cf {
                    let du = coef.a0 * u[na]
                        + coef.a1 * self.u_prev[na]
                        + coef.a2 * self.u_prev2[na]
                        + coef.b1 * self.du_dt_prev[na];
                    du_c += nv_c[a] * du;
                }
            }
            let br = -gz / rc;
            let bz = gr / rc;
            let b_mag = br.hypot(bz);
            max_b = max_b.max(b_mag);
            elem_b.push([br, bz]);

            let m_vec = if let Some(pm) = &prop.mat.pm {
                let dir = self.elem_pm_dir[ei].or(prop.pm_dir).unwrap_or([0.0, 1.0]);
                let dl = dir[0].hypot(dir[1]).max(1e-12);
                let udir = [dir[0] / dl, dir[1] / dl];
                let mm = pm.magnetization(prop.temp_c);
                let np = prop.mat.nu_pm().unwrap();
                let hr = np * br - mm * udir[0];
                let hz = np * bz - mm * udir[1];
                let h_par = hr * udir[0] + hz * udir[1];
                let (margin, demag) = pm.demag_margin(h_par, prop.temp_c);
                pm_min_margin = pm_min_margin.min(margin);
                pm_demag |= demag;
                elem_demag_margin_pct.push(margin);
                elem_h.push([hr, hz]);
                Some((mm * udir[0], mm * udir[1], np))
            } else {
                let nu = prop.mat.bh.eval_nu_dnu(b_mag * b_mag).0;
                elem_demag_margin_pct.push(100.0);
                elem_h.push([nu * br, nu * bz]);
                None
            };

            let psi_r = reg_psi_solid.get(&rid).copied().unwrap_or(0.0);
            let j_extra = reg_j_extra.get(&rid).copied().unwrap_or(0.0);
            let vel_z = prop.vel_z;
            let jphi_c = prop.j_src + j_extra - (sigma / rc) * (du_c + vel_z * gz) + (sigma / rc) * psi_r;
            elem_jphi.push(jphi_c);

            let mut vol_e = 0.0;
            let mut p_eddy = 0.0;
            let n_gp = if use_geom { self.elem_geom[ei].n_gp } else { qpts.len() };
            for q in 0..n_gp {
                let (nv, dn_q, xq, wt) = if use_geom {
                    let g = &self.elem_geom[ei].gps[q];
                    (g.nv, g.dn, g.xq, g.wt)
                } else {
                    let (xi, eta, wq) = qpts[q];
                    let (nv, dn_q, xq, detj) = eval_tri_gp(&coords[..nloc], self.is_tri6, xi, eta)?;
                    (nv, dn_q, xq, wq * detj)
                };
                let rq = xq[0].max(rf);
                let dv = wt * two_pi * rq;
                vol_e += dv;
                let mut gqr = 0.0;
                let mut gqz = 0.0;
                let mut du_q = 0.0;
                for (a, &na) in elem.iter().enumerate() {
                    gqr += dn_q[a][0] * u[na];
                    gqz += dn_q[a][1] * u[na];
                    if let Some(coef) = cf {
                        let du = coef.a0 * u[na]
                            + coef.a1 * self.u_prev[na]
                            + coef.a2 * self.u_prev2[na]
                            + coef.b1 * self.du_dt_prev[na];
                        du_q += nv[a] * du;
                    }
                }
                let bqr = -gqz / rq;
                let bqz = gqr / rq;
                let bq = bqr.hypot(bqz);
                if let Some((mr, mz, np)) = m_vec {
                    let hr = np * bqr - mr;
                    let hz = np * bqz - mz;
                    let w_d = 0.5 * (hr * hr + hz * hz) / np;
                    let wp_d = bqr * hr + bqz * hz - w_d;
                    total_energy += dv * w_d;
                    total_coenergy += dv * wp_d;
                } else {
                    let w_d = prop.mat.bh.energy_density(bq);
                    let hq = prop.mat.bh.h_of_b(bq);
                    let wp_d = prop.mat.bh.coenergy_density(hq);
                    total_energy += dv * w_d;
                    total_coenergy += dv * wp_d;
                }
                if sigma > 0.0 && (cf.is_some() || vel_z != 0.0) {
                    let e_phi = (-du_q - vel_z * gqz + psi_r) / rq;
                    p_eddy += dv * sigma * e_phi * e_phi;
                }
            }
            let loss_d = if vol_e > 0.0 { p_eddy / vol_e } else { 0.0 };
            elem_eddy_loss.push(loss_d);
            total_eddy_loss += p_eddy;
        }

        // Exterior free-space magnetic energy (and coenergy, as exterior air is linear nu_0)
        // captured by Kelvin-Robin boundary integrals: W_ext = 2*pi * 0.5 * u_free^T K_robin u_free.
        if !self.robin_trips.is_empty() {
            let mut u_free = vec![0.0; self.dof_map.n_free];
            for (ni, &dof) in self.dof_map.dof.iter().enumerate() {
                if let Some(d) = dof {
                    u_free[d] = u[ni];
                }
            }
            let mut w_robin_over_2pi = 0.0;
            for &(i, j, v) in &self.robin_trips {
                w_robin_over_2pi += 0.5 * v * u_free[i] * u_free[j];
            }
            let w_ext = two_pi * w_robin_over_2pi;
            total_energy += w_ext;
            total_coenergy += w_ext;
        }

        let mut winding_flux_linkage = Vec::with_capacity(self.windings.len());
        let mut winding_copper_loss = Vec::with_capacity(self.windings.len());
        for (wk, w) in self.windings.iter().enumerate() {
            let cur = w_cur.get(wk).copied().unwrap_or(0.0);
            let r_t = w.resistance_at_temp();
            winding_copper_loss.push(r_t * cur * cur);
            let mut psi = 0.0;
            if !w.solid {
                for arm in &self.compiled_windings[wk].arms {
                    for (i, &c) in arm.vec_full.iter().enumerate() {
                        psi += two_pi * c * u[i];
                    }
                }
            }
            winding_flux_linkage.push(psi);
        }

        Ok(AxiSolution {
            u: u.to_vec(),
            elem_b,
            elem_h,
            elem_jphi,
            elem_eddy_loss,
            elem_demag_margin_pct,
            max_b,
            total_energy,
            total_coenergy,
            total_eddy_loss,
            winding_currents: w_cur.to_vec(),
            winding_voltages: w_volt.to_vec(),
            winding_flux_linkage,
            winding_copper_loss,
            pm_min_demag_margin_pct: if pm_min_margin.is_finite() { pm_min_margin } else { 100.0 },
            pm_demagnetized: pm_demag,
            newton_iters: iters,
        })
    }

    /// Evaluates on-axis axial magnetic flux density $B_z(0, z)$ [T] cleanly without $0/0$:
    /// * On `Tri6`: L'Hôpital's rule $B_z(0, z) = \left.\frac{\partial^2 u}{\partial r^2}\right|_{r=0}$
    ///   averaged over elements containing $(0, z)$ (or element containing $[0, z]$).
    /// * On `Tri3`: weighted Gauss-point / quadratic radial extrapolation from adjacent non-axis elements.
    pub fn eval_axis_bz(&self, sol: &AxiSolution, z: f64) -> Option<f64> {
        let mut best_elem = None;
        let mut best_dist = f64::INFINITY;
        for (ei, elem) in self.elems.iter().enumerate() {
            let p0 = self.nodes[elem[0]];
            let p1 = self.nodes[elem[1]];
            let p2 = self.nodes[elem[2]];
            let r_min = p0[0].min(p1[0]).min(p2[0]);
            if r_min > 1e-8 * self.l_char {
                continue;
            }
            let z_lo = p0[1].min(p1[1]).min(p2[1]);
            let z_hi = p0[1].max(p1[1]).max(p2[1]);
            if z >= z_lo - 1e-9 * self.l_char && z <= z_hi + 1e-9 * self.l_char {
                best_elem = Some(ei);
                break;
            }
            let dz = ((z_lo + z_hi) * 0.5 - z).abs();
            if dz < best_dist {
                best_dist = dz;
                best_elem = Some(ei);
            }
        }
        let ei = best_elem?;
        let elem = &self.elems[ei];

        if self.is_tri6 {
            // L'Hopital: average d^2 u / dr^2 across all axis elements overlapping z
            let mut sum_lhop = 0.0;
            let mut cnt = 0usize;
            for el in &self.elems {
                let p0 = self.nodes[el[0]];
                let p1 = self.nodes[el[1]];
                let p2 = self.nodes[el[2]];
                if p0[0].min(p1[0]).min(p2[0]) > 1e-8 * self.l_char {
                    continue;
                }
                let z_lo = p0[1].min(p1[1]).min(p2[1]);
                let z_hi = p0[1].max(p1[1]).max(p2[1]);
                if z < z_lo - 1e-9 * self.l_char || z > z_hi + 1e-9 * self.l_char {
                    continue;
                }
                let j00 = p1[0] - p0[0];
                let j01 = p2[0] - p0[0];
                let j10 = p1[1] - p0[1];
                let j11 = p2[1] - p0[1];
                let det = j00 * j11 - j01 * j10;
                if det.abs() > 1e-24 {
                    let inv_j00 = j11 / det;
                    let inv_j10 = -j10 / det;
                    let u_xx = 4.0 * (sol.u[el[0]] + sol.u[el[1]] - 2.0 * sol.u[el[3]]);
                    let u_yy = 4.0 * (sol.u[el[0]] + sol.u[el[2]] - 2.0 * sol.u[el[5]]);
                    let u_xy = 4.0 * (sol.u[el[0]] + sol.u[el[4]] - sol.u[el[3]] - sol.u[el[5]]);
                    let d2u_dr2 =
                        inv_j00 * (u_xx * inv_j00 + u_xy * inv_j10) + inv_j10 * (u_xy * inv_j00 + u_yy * inv_j10);
                    sum_lhop += d2u_dr2;
                    cnt += 1;
                }
            }
            if cnt > 0 {
                return Some(sum_lhop / cnt as f64);
            }
        }

        // Fallback / Tri3: area-weighted Gauss average over elements near (0, z)
        // Prefer non-axis elements in 2-ring around `elem` when available (avoids linear-on-r^2 bias at axis layer)
        let q3 = tri3_quad();
        let q7 = tri6_quad();
        let qpts: &[(f64, f64, f64)] = if self.is_tri6 { &q7 } else { &q3 };
        let z_span = (self.nodes[elem[0]][1] - self.nodes[elem[1]][1])
            .abs()
            .max((self.nodes[elem[0]][1] - self.nodes[elem[2]][1]).abs())
            .max(1e-6 * self.l_char);
        let mut sum_bz = 0.0;
        let mut sum_w = 0.0;
        for (ej, el) in self.elems.iter().enumerate() {
            let coords: Vec<[f64; 2]> = el.iter().map(|&k| self.nodes[k]).collect();
            let rc = (coords[0][0] + coords[1][0] + coords[2][0]) / 3.0;
            let zc = (coords[0][1] + coords[1][1] + coords[2][1]) / 3.0;
            if (zc - z).abs() <= 2.5 * z_span && rc <= 4.0 * z_span {
                // Skip axis-touching Tri3 elements if we already find outer ring elements, else include
                let _ = ej;
                for &(xi, eta, wq) in qpts {
                    if let Ok((_, dn, xq, detj)) = eval_tri_gp(&coords, self.is_tri6, xi, eta) {
                        let rq = xq[0].max(self.r_floor());
                        let mut gr = 0.0;
                        for (a, &na) in el.iter().enumerate() {
                            gr += dn[a][0] * sol.u[na];
                        }
                        let w = wq * detj;
                        sum_bz += w * (gr / rq);
                        sum_w += w;
                    }
                }
            }
        }
        if sum_w > 0.0 { Some(sum_bz / sum_w) } else { Some(sol.elem_b[ei][1]) }
    }

    /// Evaluates field at an arbitrary point `[r, z]` ($r \ge 0$).
    pub fn eval_field_at(&self, sol: &AxiSolution, rz: [f64; 2]) -> Option<AxiFieldSample> {
        let r = rz[0];
        let z = rz[1];
        if r <= 1e-8 * self.l_char {
            let bz = self.eval_axis_bz(sol, z)?;
            for (ei, elem) in self.elems.iter().enumerate() {
                let p0 = self.nodes[elem[0]];
                let p1 = self.nodes[elem[1]];
                let p2 = self.nodes[elem[2]];
                let det = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
                if det.abs() <= 1e-24 {
                    continue;
                }
                let xi = ((r - p0[0]) * (p2[1] - p0[1]) - (z - p0[1]) * (p2[0] - p0[0])) / det;
                let eta = ((p1[0] - p0[0]) * (z - p0[1]) - (p1[1] - p0[1]) * (r - p0[0])) / det;
                if xi >= -1e-6 && eta >= -1e-6 && (1.0 - xi - eta) >= -1e-6 {
                    let region = self.mesh.elem_region_of(ei);
                    let prop = self.region_of(ei);
                    let hz = if let Some(pm) = &prop.mat.pm {
                        let dir = self.elem_pm_dir[ei].or(prop.pm_dir).unwrap_or([0.0, 1.0]);
                        let dl = dir[0].hypot(dir[1]).max(1e-12);
                        let mm = pm.magnetization(prop.temp_c);
                        prop.mat.nu_pm().unwrap() * bz - mm * dir[1] / dl
                    } else {
                        prop.mat.bh.eval_nu_dnu(bz * bz).0 * bz
                    };
                    return Some(AxiFieldSample { u: 0.0, a_phi: 0.0, b: [0.0, bz], h: [0.0, hz], j_phi: 0.0, region });
                }
            }
            return None;
        }

        for (ei, elem) in self.elems.iter().enumerate() {
            let p0 = self.nodes[elem[0]];
            let p1 = self.nodes[elem[1]];
            let p2 = self.nodes[elem[2]];
            let det = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
            if det.abs() <= 1e-24 {
                continue;
            }
            let xi = ((r - p0[0]) * (p2[1] - p0[1]) - (z - p0[1]) * (p2[0] - p0[0])) / det;
            let eta = ((p1[0] - p0[0]) * (z - p0[1]) - (p1[1] - p0[1]) * (r - p0[0])) / det;
            let l0 = 1.0 - xi - eta;
            if xi >= -1e-7 && eta >= -1e-7 && l0 >= -1e-7 {
                let coords: Vec<[f64; 2]> = elem.iter().map(|&k| self.nodes[k]).collect();
                let (nv, dn, _, _) =
                    eval_tri_gp(&coords, self.is_tri6, xi.clamp(0.0, 1.0), eta.clamp(0.0, 1.0)).ok()?;
                let mut u_v = 0.0;
                let mut gr = 0.0;
                let mut gz = 0.0;
                for (a, &na) in elem.iter().enumerate() {
                    u_v += nv[a] * sol.u[na];
                    gr += dn[a][0] * sol.u[na];
                    gz += dn[a][1] * sol.u[na];
                }
                let br = -gz / r;
                let bz = gr / r;
                let prop = self.region_of(ei);
                let h = if let Some(pm) = &prop.mat.pm {
                    let dir = self.elem_pm_dir[ei].or(prop.pm_dir).unwrap_or([0.0, 1.0]);
                    let dl = dir[0].hypot(dir[1]).max(1e-12);
                    let mm = pm.magnetization(prop.temp_c);
                    let np = prop.mat.nu_pm().unwrap();
                    [np * br - mm * dir[0] / dl, np * bz - mm * dir[1] / dl]
                } else {
                    let nu = prop.mat.bh.eval_nu_dnu(br * br + bz * bz).0;
                    [nu * br, nu * bz]
                };
                return Some(AxiFieldSample {
                    u: u_v,
                    a_phi: u_v / r,
                    b: [br, bz],
                    h,
                    j_phi: sol.elem_jphi.get(ei).copied().unwrap_or(0.0),
                    region: self.mesh.elem_region_of(ei),
                });
            }
        }
        None
    }

    pub fn inductance_matrix(&mut self, sol: &AxiSolution, incremental: bool) -> Result<Vec<Vec<f64>>, String> {
        if !self.prepared {
            self.prepare()?;
        }
        let stranded: Vec<usize> = self.windings.iter().enumerate().filter(|(_, w)| !w.solid).map(|(k, _)| k).collect();
        let nw = stranded.len();
        if nw == 0 {
            return Ok(vec![]);
        }
        let is_linear = self.is_linear();
        let linear_key = if is_linear {
            let mut key = self.epoch;
            let mut reg_mix = 0u64;
            for (&rid, rp) in &self.regions {
                let nu = rp.mat.nu_pm().unwrap_or_else(|| rp.mat.bh.eval_nu_dnu(0.0).0);
                reg_mix ^= mix_u64(rid as u64, nu.to_bits());
            }
            key = mix_u64(key, reg_mix);
            for &wk in &stranded {
                key = mix_u64(key, wk as u64);
                key = mix_u64(key, self.windings[wk].l_end.to_bits());
            }
            if let Some((cached_key, ref lmat)) = self.lin_inductance
                && cached_key == key
            {
                return Ok(lmat.clone());
            }
            Some(key)
        } else {
            None
        };

        let nf = self.dof_map.n_free;
        let nloc_est = if self.is_tri6 { 6 } else { 3 };
        let mut trips = Vec::with_capacity(self.robin_trips.len() + self.elems.len() * nloc_est * nloc_est);
        trips.extend_from_slice(&self.robin_trips);
        let use_geom = self.elem_geom.len() == self.elems.len();
        let q3 = tri3_quad();
        let q7 = tri6_quad();
        let qpts: &[(f64, f64, f64)] = if self.is_tri6 { &q7 } else { &q3 };
        let rf = self.r_floor();
        let two_pi = 2.0 * PI;

        for (ei, elem) in self.elems.iter().enumerate() {
            let prop = self.region_of(ei);
            let nloc = elem.len();
            let mut ke = [0.0; 36];
            let nu_pm = prop.mat.nu_pm();
            let mut coords = [[0.0; 2]; 6];
            if !use_geom {
                for a in 0..nloc {
                    coords[a] = self.nodes[elem[a]];
                }
            }
            let n_gp = if use_geom { self.elem_geom[ei].n_gp } else { qpts.len() };
            for q in 0..n_gp {
                let (dn, xq, wt) = if use_geom {
                    let g = &self.elem_geom[ei].gps[q];
                    (g.dn, g.xq, g.wt)
                } else {
                    let (xi, eta, wq) = qpts[q];
                    let (_, dn, xq, detj) = eval_tri_gp(&coords[..nloc], self.is_tri6, xi, eta)?;
                    (dn, xq, wq * detj)
                };
                let rq = xq[0].max(rf);
                let inv_r = 1.0 / rq;
                let inv_r2 = inv_r * inv_r;
                let mut gr = 0.0;
                let mut gz = 0.0;
                for (a, &na) in elem.iter().enumerate() {
                    gr += dn[a][0] * sol.u[na];
                    gz += dn[a][1] * sol.u[na];
                }
                let b2 = (gr * gr + gz * gz) * inv_r2;
                let (nu, dnu) = if let Some(np) = nu_pm {
                    (np, 0.0)
                } else {
                    let (nuv, dnuv) = prop.mat.bh.eval_nu_dnu(b2);
                    (nuv, if incremental { dnuv } else { 0.0 })
                };
                for a in 0..nloc {
                    let g_a = dn[a][0] * gr + dn[a][1] * gz;
                    for b in 0..nloc {
                        let d_ab = inv_r
                            * (nu * (dn[a][0] * dn[b][0] + dn[a][1] * dn[b][1])
                                + 2.0 * dnu * inv_r2 * g_a * (dn[b][0] * gr + dn[b][1] * gz));
                        ke[a * nloc + b] += wt * d_ab;
                    }
                }
            }
            for a in 0..nloc {
                if let Some(da) = self.dof_map.dof[elem[a]] {
                    for b in 0..nloc {
                        if let Some(db) = self.dof_map.dof[elem[b]] {
                            trips.push((da, db, ke[a * nloc + b]));
                        }
                    }
                }
            }
        }

        let rhs = Mat::<f64>::from_fn(nf, nw, |r, c| {
            let wk = stranded[c];
            self.compiled_windings[wk].arms.iter().map(|arm| arm.vec_free[r]).sum()
        });
        let u_cols = self.cache_ind.solve_multi_spd(nf, self.epoch, &trips, &rhs)?;
        let mut lmat = vec![vec![0.0; nw]; nw];
        for i in 0..nw {
            let wi = stranded[i];
            for j in 0..nw {
                let mut psi = 0.0;
                for arm in &self.compiled_windings[wi].arms {
                    for r in 0..nf {
                        psi += two_pi * arm.vec_free[r] * u_cols[(r, j)];
                    }
                }
                if i == j {
                    psi += self.windings[wi].l_end;
                }
                lmat[i][j] = psi;
            }
        }
        if let Some(key) = linear_key {
            self.lin_inductance = Some((key, lmat.clone()));
        }
        Ok(lmat)
    }
}
