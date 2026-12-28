//! 3D $H(\text{curl})$ first-order Nedelec (Whitney 1-form) edge-element solver ($\mathbf{A}$–$V$)
//! on `Tet4` meshes using `faer` sparse $LL^T$ / $LU$.
//!
//! Basis functions on tetrahedron $e$ for local edge $m = (a \to b)$ with canonical orientation
//! sign $s_m \in \{+1, -1\}$:
//! $$\mathbf{w}_m(\mathbf{x}) = s_m \left(\lambda_a \nabla\lambda_b - \lambda_b \nabla\lambda_a\right), \qquad
//!   \nabla\times\mathbf{w}_m = 2 s_m \left(\nabla\lambda_a \times \nabla\lambda_b\right).$$
//!
//! Studies supported:
//! * **Static magnetostatics (`solve_edge_static`):** Linear and nonlinear $\nu(|\mathbf{B}|)$ via
//!   exact consistent Newton–Raphson + Armijo line search, with tree-cotree gauge and/or
//!   Lorentz mass regularization $\epsilon_{\text{reg}} \nu_0 h_e^{-2} \int \mathbf{A}\cdot\mathbf{v}\, d\Omega$.
//! * **Time-harmonic MQS (`solve_edge_harmonic`):** Complex $\mathbf{A}$–$V$ system with
//!   $U = V / (j\omega)$ scaling (complex symmetric matrix solved via `faer` sparse `Lu`).
//! * **Transient MQS (`EdgeTransientSolver`):** Backward Euler $\mathbf{A}$–$V$ with
//!   $\tilde{V} = \Delta t\, V$ symmetric positive-definite formulation (linear and nonlinear).
//! * **Post-processing & forces:** Element $\mathbf{B}, \mathbf{H}, \mathbf{J}_e$, Joule loss
//!   density, stored energy, co-energy, volumetric Lorentz force/torque, Maxwell stress tensor,
//!   and Coulomb–Eggs virtual work force/torque.
//!
//! All quantities are in SI units: coordinates [m], $\mathbf{A}$ [Wb/m], edge DOFs $a_e$ [Wb],
//! $V$ [V], $\mathbf{B}$ [T], $\mathbf{H}$ [A/m], $\mathbf{J}$ [A/m²], $\sigma$ [S/m], power [W],
//! energy [J], force [N], torque [N·m].

use crate::exec::{ParSparseLlt as Llt, ParSparseLu as Lu, ParSymbolicLlt as SymbolicLlt, ParSymbolicLu as SymbolicLu};
use crate::fe::{ElemShape, Mesh};
use crate::mag::fem3d_scalar::{mst_traction, tet4_grad_vol};
use crate::mag::gauge::{EdgeMesh, SpanningTreeGauge, TET_EDGES, build_spanning_tree, build_spanning_tree_av};
use crate::mag::materials::MagMaterial;
use crate::mag::{MU0, sweep_worker_count};
use crate::pde::accel::{self, NativeSparseFactor, SparseKind};
use faer::sparse::{SparseColMat, SparseColMatRef, SymbolicSparseColMat, Triplet};
use faer::{MatMut, Side};
use num_complex::Complex64;
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use crate::math::{
    v3_add as add3, v3_cross as cross3, v3_dot as dot3, v3_norm as norm3, v3_scale as scale3, v3_sub as sub3,
};

#[inline]
fn unit_or_zero3(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a);
    if n > 1e-30 { scale3(a, 1.0 / n) } else { [0.0; 3] }
}

fn mesh_domain_diag(mesh: &Mesh) -> f64 {
    if mesh.nodes.is_empty() {
        return 1.0;
    }
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &mesh.nodes {
        for d in 0..3 {
            lo[d] = lo[d].min(p[d]);
            hi[d] = hi[d].max(p[d]);
        }
    }
    let dx = hi[0] - lo[0];
    let dy = hi[1] - lo[1];
    let dz = hi[2] - lo[2];
    (dx * dx + dy * dy + dz * dz).sqrt().max(1e-12)
}

/// 4-point symmetric Hammer/Keast quadrature on a tetrahedron for distributed $\mathbf{J}_s(\mathbf{x})$.
const QUAD4_PTS: [[f64; 4]; 4] = [
    [0.5854101966249685, 0.1381966011250105, 0.1381966011250105, 0.1381966011250105],
    [0.1381966011250105, 0.5854101966249685, 0.1381966011250105, 0.1381966011250105],
    [0.1381966011250105, 0.1381966011250105, 0.5854101966249685, 0.1381966011250105],
    [0.1381966011250105, 0.1381966011250105, 0.1381966011250105, 0.5854101966249685],
];
const QUAD4_WTS: [f64; 4] = [0.25, 0.25, 0.25, 0.25];

/// Gauge enforcement mode for 3D edge elements.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EdgeGauge {
    /// Exact tree-cotree gauge setting $a_e = 0$ on spanning tree $\mathcal{T}$.
    TreeCotree,
    /// Small Lorentz mass regularization $\epsilon_{\text{reg}} \nu_0 h_e^{-2} \int \mathbf{A}\cdot\mathbf{v}\,d\Omega$
    /// with no tree elimination (`eps_rel ~ 1e-6`).
    Regularized { eps_rel: f64 },
    /// Tree-cotree gauge combined with small regularization (helpful with disconnected non-conducting islands).
    TreeCotreePlusReg { eps_rel: f64 },
}

impl Default for EdgeGauge {
    fn default() -> Self {
        EdgeGauge::TreeCotree
    }
}

/// Per-region constitutive specification for 3D edge-element solvers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeRegionSpec {
    pub material_idx: usize,
    pub temp_c: f64,
    pub pm_dir: [f64; 3],
}

impl Default for EdgeRegionSpec {
    fn default() -> Self {
        Self { material_idx: 0, temp_c: 25.0, pm_dir: [0.0, 0.0, 1.0] }
    }
}

/// Dirichlet edge condition fixing circulation $a_e = \int_{u\to v} \mathbf{A}\cdot d\mathbf{l}$ [Wb].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeDirichletBc {
    pub edge: usize,
    pub value: f64,
}

/// Complex Dirichlet edge condition for time-harmonic MQS [Wb].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeDirichletComplexBc {
    pub edge: usize,
    pub value: Complex64,
}

/// Dirichlet electric scalar potential BC at a conducting node [V].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoltageDirichletBc {
    pub node: u32,
    pub value: f64,
}

/// Complex Dirichlet electric scalar potential BC for time-harmonic MQS [V].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoltageDirichletComplexBc {
    pub node: u32,
    pub value: Complex64,
}

/// Neumann boundary condition prescribing external magnetic field $\mathbf{H}_{\text{ext}}$ [A/m]
/// on an outer tetrahedral facet (`elem`, `face`), entering weak form as $\int (\mathbf{H}_{\text{ext}}\times\mathbf{n}_{\text{out}})\cdot\mathbf{w}\,d\Gamma$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeNeumannFace {
    pub elem: usize,
    pub face: u8,
    pub h_ext: [f64; 3],
}

/// Complex Neumann boundary condition for time-harmonic MQS [A/m].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeNeumannComplexFace {
    pub elem: usize,
    pub face: u8,
    pub h_ext: [Complex64; 3],
}

/// Precomputed exact `Tet4` Whitney element operators.
struct EdgeElemCache {
    nodes: [usize; 4],
    edges: [usize; 6],
    signs: [f64; 6],
    grad: [[f64; 3]; 4],
    vol: f64,
    _h_e: f64,
    k_curl_over_mass: f64,
    curls: [[f64; 3]; 6],
    mass: [[f64; 6]; 6],
    c_av: [[f64; 4]; 6],
    k_vv: [[f64; 4]; 4],
    reg: u32,
    mat_idx: usize,
    sigma: f64,
    br_vec: [f64; 3],
    nu_rec: f64,
    centroid: [f64; 3],
}

/// Element mass-regularization coefficient `beta_e` for `Regularized` / `TreeCotreePlusReg`:
/// uses the domain-scale gauge penalty `eps_reg * nu_rec / l_dom2` (preserving `< O(eps_reg)`
/// gauge invariance) floored by `1e-9 * k_curl_over_mass` so `K_curl,e + beta_e * M_e` retains
/// >= 6.5 decimal digits (22 bits) of SPD positivity in IEEE-754 `f64` even on cleaved sliver tetrahedra.
#[inline]
fn elem_reg_coef(ec: &EdgeElemCache, eps_reg: f64, l_dom2: f64) -> f64 {
    if eps_reg <= 0.0 {
        return 0.0;
    }
    (eps_reg * ec.nu_rec / l_dom2).max(1e-9 * ec.k_curl_over_mass)
}

fn build_elem_caches(
    mesh: &Mesh,
    edge_mesh: &EdgeMesh,
    materials: &[MagMaterial],
    regions: &[EdgeRegionSpec],
    pm_dir_fn: Option<&dyn Fn(u32, [f64; 3]) -> [f64; 3]>,
) -> Result<Vec<EdgeElemCache>, String> {
    if mesh.shape != ElemShape::Tet4 {
        return Err(format!("fem3d_edge requires a Tet4 mesh, got {:?}", mesh.shape));
    }
    if mesh.elems.is_empty() {
        return Err("empty mesh passed to fem3d_edge".into());
    }
    if materials.is_empty() {
        return Err("materials slice must not be empty".into());
    }
    let n_elems = mesh.elems.len();
    let mut caches = Vec::with_capacity(n_elems);
    for ei in 0..n_elems {
        let e = &mesh.elems[ei];
        let nodes: [usize; 4] = [e[0] as usize, e[1] as usize, e[2] as usize, e[3] as usize];
        let xe: [[f64; 3]; 4] = std::array::from_fn(|k| mesh.nodes[nodes[k]]);
        let (grad, vol) = tet4_grad_vol(xe)?;
        let h_e = vol.cbrt();
        let centroid = scale3(add3(add3(xe[0], xe[1]), add3(xe[2], xe[3])), 0.25);

        let reg = mesh.elem_region_of(ei);
        let spec = regions.get(reg as usize).or_else(|| regions.first()).copied().unwrap_or_default();
        if spec.material_idx >= materials.len() {
            return Err(format!(
                "region {reg} references material index {} out of {}",
                spec.material_idx,
                materials.len()
            ));
        }
        let mat = &materials[spec.material_idx];
        let sigma = mat.sigma_at(spec.temp_c).max(0.0);
        let nu_rec = mat.bh.eval_nu_dnu(0.0).0;
        let br_vec = if let Some(pm) = &mat.pm {
            let br_mag = pm.br(spec.temp_c);
            let dir = if let Some(f) = pm_dir_fn { f(reg, centroid) } else { spec.pm_dir };
            scale3(unit_or_zero3(dir), br_mag)
        } else {
            [0.0; 3]
        };

        let edges = edge_mesh.elem_edges[ei];
        let signs = edge_mesh.elem_edge_signs[ei];

        let mut curls = [[0.0; 3]; 6];
        let mut mass = [[0.0; 6]; 6];
        let mut c_av = [[0.0; 4]; 6];
        let mut k_vv = [[0.0; 4]; 4];

        for (m, &[ia, ib]) in TET_EDGES.iter().enumerate() {
            let sm = signs[m];
            curls[m] = scale3(cross3(grad[ia], grad[ib]), 2.0 * sm);
            let gdiff = sub3(grad[ib], grad[ia]);
            for k in 0..4 {
                c_av[m][k] = sm * (vol / 4.0) * dot3(gdiff, grad[k]);
            }
            for (n, &[ic, idd]) in TET_EDGES.iter().enumerate() {
                if n < m {
                    mass[m][n] = mass[n][m];
                    continue;
                }
                let sn = signs[n];
                let t1 = (if ia == ic { 2.0 } else { 1.0 }) * dot3(grad[ib], grad[idd]);
                let t2 = (if ia == idd { 2.0 } else { 1.0 }) * dot3(grad[ib], grad[ic]);
                let t3 = (if ib == ic { 2.0 } else { 1.0 }) * dot3(grad[ia], grad[idd]);
                let t4 = (if ib == idd { 2.0 } else { 1.0 }) * dot3(grad[ia], grad[ic]);
                let val = sm * sn * (vol / 20.0) * (t1 - t2 - t3 + t4);
                mass[m][n] = val;
                mass[n][m] = val;
            }
        }
        for i in 0..4 {
            for j in i..4 {
                let v = vol * dot3(grad[i], grad[j]);
                k_vv[i][j] = v;
                k_vv[j][i] = v;
            }
        }

        let mut k_diag_max = 0.0_f64;
        let mut m_diag_min = f64::INFINITY;
        for m in 0..6 {
            k_diag_max = k_diag_max.max(vol * dot3(curls[m], curls[m]));
            m_diag_min = m_diag_min.min(mass[m][m]);
        }
        let k_curl_over_mass = if m_diag_min > 0.0 { nu_rec * k_diag_max / m_diag_min } else { 0.0 };

        caches.push(EdgeElemCache {
            nodes,
            edges,
            signs,
            grad,
            vol,
            _h_e: h_e,
            k_curl_over_mass,
            curls,
            mass,
            c_av,
            k_vv,
            reg,
            mat_idx: spec.material_idx,
            sigma,
            br_vec,
            nu_rec,
            centroid,
        });
    }
    Ok(caches)
}

/// Evaluate effective reluctivity `nu`, `dnu/d(b2)`, and magnetic energy density `w_bh(b)`
/// accounting for optional stacking factor `k_stack`.
fn eval_mat_nu(mat: &MagMaterial, b2: f64) -> (f64, f64, f64) {
    let ks = mat.k_stack.clamp(1e-6, 1.0);
    let b_mag = b2.max(0.0).sqrt();
    if ks >= 1.0 - 1e-12 {
        let (nu, dnu) = mat.bh.eval_nu_dnu(b2);
        let w = mat.bh.energy_density(b_mag);
        return (nu, dnu, w);
    }
    // Parallel lamination mixing: B(H) = (k_s * mu(H^2) + (1 - k_s) * mu_0) * H.
    let (mu0_fe, dmu0_fe) = mat.bh.eval_mu_dmu(0.0);
    let mu0_eff = ks * mu0_fe + (1.0 - ks) * MU0;
    if b_mag <= 1e-15 {
        let nu0 = 1.0 / mu0_eff;
        let dmu_eff0 = ks * dmu0_fe;
        let dnu0 = -dmu_eff0 / (mu0_eff * mu0_eff * mu0_eff * mu0_eff);
        return (nu0, dnu0, 0.0);
    }
    let mut h = b_mag / mu0_eff;
    for _ in 0..10 {
        let h2 = h * h;
        let (mu_fe, dmu_fe) = mat.bh.eval_mu_dmu(h2);
        let mu_eff = ks * mu_fe + (1.0 - ks) * MU0;
        let dmu_eff = ks * dmu_fe;
        let f = mu_eff * h - b_mag;
        if f.abs() <= 1e-13 * (b_mag + 1e-15) {
            break;
        }
        let df = (mu_eff + 2.0 * h2 * dmu_eff).max(0.1 * MU0);
        h = (h - f / df).max(0.0);
    }
    let h2 = h * h;
    let (mu_fe, dmu_fe) = mat.bh.eval_mu_dmu(h2);
    let mu_eff = ks * mu_fe + (1.0 - ks) * MU0;
    let dmu_eff = ks * dmu_fe;
    let db_dh = (mu_eff + 2.0 * h2 * dmu_eff).max(0.1 * MU0);
    let dh_db = 1.0 / db_dh;
    let nu = h / b_mag;
    let dnu = (dh_db - nu) / (2.0 * b2);
    let co = ks * mat.bh.coenergy_density(h) + 0.5 * (1.0 - ks) * MU0 * h2;
    let w = (b_mag * h - co).max(0.0);
    (nu, dnu, w)
}

/// Outward area vector and edge RHS contribution for Neumann face `(elem, face)` with field `h_ext`.
fn neumann_face_geom(mesh: &Mesh, ec: &EdgeElemCache, face_idx: u8) -> Result<([f64; 3], f64, [f64; 4]), String> {
    let faces = ElemShape::Tet4.faces();
    let fi = face_idx as usize;
    if fi >= faces.len() {
        return Err(format!("invalid tetrahedron face index {face_idx}"));
    }
    let f = faces[fi];
    let p0 = mesh.nodes[ec.nodes[f[0]]];
    let p1 = mesh.nodes[ec.nodes[f[1]]];
    let p2 = mesh.nodes[ec.nodes[f[2]]];
    let mut n_area = scale3(cross3(sub3(p1, p0), sub3(p2, p0)), 0.5);
    let fc = scale3(add3(add3(p0, p1), p2), 1.0 / 3.0);
    // Ensure n_area points strictly outward from element centroid.
    if dot3(n_area, sub3(fc, ec.centroid)) < 0.0 {
        n_area = scale3(n_area, -1.0);
    }
    let area = norm3(n_area);
    let mut lam_c = [0.0; 4];
    for &lk in f {
        lam_c[lk] = 1.0 / 3.0;
    }
    Ok((n_area, area, lam_c))
}

#[inline]
fn find_row_pos_sorted(rows: &[usize], target: usize) -> Option<usize> {
    if rows.len() <= 16 {
        for (pos, &r) in rows.iter().enumerate() {
            if r == target {
                return Some(pos);
            }
            if r > target {
                return None;
            }
        }
        None
    } else {
        rows.binary_search(&target).ok()
    }
}

fn build_triplet_slot_map<T>(
    csc: &SparseColMat<usize, T>,
    trips: &[Triplet<usize, usize, T>],
) -> (Vec<usize>, Vec<(usize, usize)>) {
    let symbolic = csc.symbolic();
    let mut slot_map = Vec::with_capacity(trips.len());
    let mut slot_coords = Vec::with_capacity(trips.len());
    for t in trips {
        let range = symbolic.col_range(t.col);
        let rows = &symbolic.row_idx()[range.clone()];
        let pos = find_row_pos_sorted(rows, t.row).expect("triplet present in freshly built CSC");
        slot_map.push(range.start + pos);
        slot_coords.push((t.row, t.col));
    }
    (slot_map, slot_coords)
}

fn scatter_faer_triplets<T: Copy + std::ops::AddAssign>(
    csc: &mut SparseColMat<usize, T>,
    zero: T,
    slot_map: &[usize],
    slot_coords: &[(usize, usize)],
    trips: &[Triplet<usize, usize, T>],
) -> bool {
    let n = csc.nrows();
    let (symbolic, vals) = csc.parts_mut();
    vals.fill(zero);
    let mut fallback_from = 0usize;
    if trips.len() == slot_map.len() {
        let mut matched = true;
        for (k, t) in trips.iter().enumerate() {
            if (t.row, t.col) == slot_coords[k] {
                vals[slot_map[k]] += t.val;
            } else {
                fallback_from = k;
                matched = false;
                break;
            }
        }
        if matched {
            return true;
        }
    }
    for t in &trips[fallback_from..] {
        if t.row >= n || t.col >= n {
            return false;
        }
        let range = symbolic.col_range(t.col);
        let rows = &symbolic.row_idx()[range.clone()];
        let Some(pos) = find_row_pos_sorted(rows, t.row) else {
            return false;
        };
        vals[range.start + pos] += t.val;
    }
    true
}

enum EdgeCachedFactor {
    Llt(Llt<f64>),
    Lu(Lu<f64>),
}

impl EdgeCachedFactor {
    #[inline]
    fn solve_in_place_vec(&self, buf: &mut [f64], n: usize) {
        let view = MatMut::from_column_major_slice_mut(buf, n, 1);
        match self {
            EdgeCachedFactor::Llt(llt) => llt.solve_in_place(view),
            EdgeCachedFactor::Lu(lu) => lu.solve_in_place(view),
        }
    }
}

struct EdgeNativeCached {
    factor: NativeSparseFactor,
    csc_to_native: Vec<usize>,
    vals: Vec<f64>,
}

enum EdgeActiveNumeric {
    None,
    Native,
    Faer(EdgeCachedFactor),
}

impl Default for EdgeActiveNumeric {
    fn default() -> Self {
        EdgeActiveNumeric::None
    }
}

fn build_edge_native_from_csc(csc: &SparseColMat<usize, f64>, kind: SparseKind) -> Result<EdgeNativeCached, String> {
    let n = csc.nrows();
    let lower_only = matches!(kind, SparseKind::Cholesky | SparseKind::Ldlt);
    let symbolic = csc.symbolic();
    let row_src = symbolic.row_idx();
    let val_src = csc.val();
    let total_src = val_src.len();

    let mut col_ptr = Vec::with_capacity(n + 1);
    col_ptr.push(0i64);
    let mut row_idx = Vec::with_capacity(if lower_only { total_src / 2 + n } else { total_src });
    let mut vals = Vec::with_capacity(if lower_only { total_src / 2 + n } else { total_src });
    let mut csc_to_native = vec![usize::MAX; total_src];

    for j in 0..n {
        let range = symbolic.col_range(j);
        let mut prev_r: i32 = -1;
        for k in range {
            let r = row_src[k];
            if lower_only && r < j {
                continue;
            }
            let r_i32 = r as i32;
            if r_i32 <= prev_r {
                return Err("edge native sparse factor: CSC column rows not strictly increasing".into());
            }
            prev_r = r_i32;
            csc_to_native[k] = vals.len();
            row_idx.push(r_i32);
            vals.push(val_src[k]);
        }
        col_ptr.push(vals.len() as i64);
    }
    if vals.is_empty() {
        return Err("edge native sparse factor: empty CSC matrix".into());
    }
    let factor = NativeSparseFactor::factor_from_csc_validated(n, &col_ptr, &row_idx, &vals, kind)?;
    Ok(EdgeNativeCached { factor, csc_to_native, vals })
}

/// Reusable CSC value buffer, symbolic Cholesky / LU cache, persistent native Accelerate / MKL
/// handle, and optional cached numeric factor for real 3D edge FEM solves.
#[derive(Default)]
struct EdgeRealSparseCache {
    n: usize,
    csc: Option<SparseColMat<usize, f64>>,
    slot_map: Vec<usize>,
    slot_coords: Vec<(usize, usize)>,
    sym_llt: Option<SymbolicLlt>,
    sym_lu: Option<SymbolicLu>,
    num_key: Option<u64>,
    native: Option<EdgeNativeCached>,
    active: EdgeActiveNumeric,
}

impl EdgeRealSparseCache {
    fn invalidate(&mut self) {
        self.n = 0;
        self.csc = None;
        self.slot_map.clear();
        self.slot_coords.clear();
        self.sym_llt = None;
        self.sym_lu = None;
        self.num_key = None;
        self.native = None;
        self.active = EdgeActiveNumeric::None;
    }

    fn has_numeric(&self, n: usize, key: u64) -> bool {
        self.n == n && self.num_key == Some(key) && !matches!(self.active, EdgeActiveNumeric::None)
    }

    fn solve_cached_numeric_only(&self, n: usize, key: u64, rhs: &[f64]) -> Option<Vec<f64>> {
        if n == 0 {
            return Some(Vec::new());
        }
        if self.n != n || self.num_key != Some(key) {
            return None;
        }
        match &self.active {
            EdgeActiveNumeric::None => None,
            EdgeActiveNumeric::Native => self.native.as_ref()?.factor.solve(rhs).ok(),
            EdgeActiveNumeric::Faer(fac) => {
                let mut out = rhs.to_vec();
                fac.solve_in_place_vec(&mut out, n);
                Some(out)
            }
        }
    }
}

struct EdgeHarmonicPrepared {
    key: u64,
    n_nodes: usize,
    n_edges: usize,
    n_tot: usize,
    n_a_free: usize,
    caches: Vec<EdgeElemCache>,
    v_fixed_val: Vec<Complex64>,
    v_free_map: Vec<Option<usize>>,
    a_dir: Vec<Complex64>,
    a_free_map: Vec<Option<usize>>,
    rhs_dir_0: Vec<Complex64>,
    rhs_dir_1: Vec<Complex64>,
    sym_csc: Option<SymbolicSparseColMat<usize>>,
    k_real: Vec<f64>,
    m_imag: Vec<f64>,
    sym_lu: Option<Arc<faer::sparse::linalg::lu::SymbolicLu<usize>>>,
}

/// Reusable element operators, gauge tree, invariant CSC pattern, affine `(K_real, M_imag)`
/// value vectors, and symbolic LU cache for repeated time-harmonic 3D edge FEM solves
/// (e.g. frequency sweeps on a fixed mesh topology).
#[derive(Default)]
pub struct EdgeHarmonicCache {
    prep: Option<EdgeHarmonicPrepared>,
}

impl EdgeHarmonicCache {
    pub fn invalidate(&mut self) {
        self.prep = None;
    }
}

fn solve_real_spd_or_lu_cached(
    n: usize,
    trips: &[Triplet<usize, usize, f64>],
    rhs: &[f64],
    cache: &mut EdgeRealSparseCache,
    cache_key: Option<u64>,
) -> Result<Vec<f64>, String> {
    if n == 0 {
        return Ok(Vec::new());
    }
    cache.num_key = None;
    cache.active = EdgeActiveNumeric::None;
    let mut reused = false;
    if cache.n == n
        && let Some(csc) = cache.csc.as_mut()
        && scatter_faer_triplets(csc, 0.0, &cache.slot_map, &cache.slot_coords, trips)
    {
        reused = true;
    }
    if !reused {
        let mat = SparseColMat::<usize, f64>::try_new_from_triplets(n, n, trips)
            .map_err(|e| format!("3D edge sparse assembly failed: {e:?}"))?;
        let (slot_map, slot_coords) = build_triplet_slot_map(&mat, trips);
        cache.sym_llt = None;
        cache.sym_lu = None;
        cache.native = None;
        cache.n = n;
        cache.csc = Some(mat);
        cache.slot_map = slot_map;
        cache.slot_coords = slot_coords;
    }
    let mat = cache.csc.as_ref().unwrap();

    if accel::should_use_native_sparse(n) {
        let mut refactored = false;
        if let Some(nat) = cache.native.as_mut() {
            let src_vals = mat.val();
            if nat.csc_to_native.len() == src_vals.len() {
                for (k, &v) in src_vals.iter().enumerate() {
                    let dst = nat.csc_to_native[k];
                    if dst != usize::MAX {
                        nat.vals[dst] = v;
                    }
                }
                if nat.factor.refactor(&nat.vals).is_ok() {
                    refactored = true;
                }
            }
        }
        if !refactored {
            cache.native = None;
            for kind in [SparseKind::Cholesky, SparseKind::Ldlt, SparseKind::Lu] {
                if let Ok(nat) = build_edge_native_from_csc(mat, kind) {
                    cache.native = Some(nat);
                    refactored = true;
                    break;
                }
            }
        }
        if refactored && let Some(nat) = cache.native.as_ref() {
            if let Ok(out) = nat.factor.solve(rhs) {
                cache.active = EdgeActiveNumeric::Native;
                cache.num_key = cache_key;
                return Ok(out);
            }
        }
    }

    let mut out = rhs.to_vec();
    if cache.sym_llt.is_none() {
        cache.sym_llt = SymbolicLlt::try_new(mat.symbolic(), Side::Lower).ok();
    }
    if let Some(s) = cache.sym_llt.as_ref()
        && let Ok(llt) = Llt::try_new_with_symbolic(s.clone(), mat.as_ref(), Side::Lower)
    {
        llt.solve_in_place(MatMut::from_column_major_slice_mut(&mut out, n, 1));
        if let Some(k) = cache_key {
            cache.num_key = Some(k);
            cache.active = EdgeActiveNumeric::Faer(EdgeCachedFactor::Llt(llt));
        }
        return Ok(out);
    }
    if cache.sym_lu.is_none() {
        cache.sym_lu =
            Some(SymbolicLu::try_new(mat.symbolic()).map_err(|e| format!("edge symbolic LU failed: {e:?}"))?);
    }
    let lu = Lu::try_new_with_symbolic(cache.sym_lu.as_ref().unwrap().clone(), mat.as_ref())
        .map_err(|e| format!("edge LU failed: {e:?}"))?;
    lu.solve_in_place(MatMut::from_column_major_slice_mut(&mut out, n, 1));
    if let Some(k) = cache_key {
        cache.num_key = Some(k);
        cache.active = EdgeActiveNumeric::Faer(EdgeCachedFactor::Lu(lu));
    }
    Ok(out)
}

fn solve_real_spd_or_lu(
    n: usize,
    trips: &[Triplet<usize, usize, f64>],
    rhs: &[f64],
    cache: &mut EdgeRealSparseCache,
) -> Result<Vec<f64>, String> {
    solve_real_spd_or_lu_cached(n, trips, rhs, cache, None)
}

// ==============================================================================
// 1. Static Magnetostatics (H(curl))
// ==============================================================================

/// Configuration for `solve_edge_static`.
pub struct EdgeStaticConfig<'a> {
    pub regions: &'a [EdgeRegionSpec],
    pub gauge: EdgeGauge,
    pub dirichlet_a: &'a [EdgeDirichletBc],
    pub neumann_h: &'a [EdgeNeumannFace],
    /// Precomputed element source current densities $\mathbf{J}_s$ [A/m²] (e.g. from `gauge::solve_solenoidal_coil_*`).
    pub elem_js: Option<&'a [[f64; 3]]>,
    /// Optional precomputed edge load vector $\mathbf{f}_J$ (length `n_edges`), skipping element
    /// integration of `elem_js` when provided.
    pub precomputed_f_j: Option<&'a [f64]>,
    /// Optional spatial $\mathbf{J}_s(reg, x)$ callback integrated via 4-pt Gauss quadrature (ignored if `elem_js` is provided).
    pub js_fn: Option<&'a dyn Fn(u32, [f64; 3]) -> [f64; 3]>,
    pub pm_dir_fn: Option<&'a dyn Fn(u32, [f64; 3]) -> [f64; 3]>,
    pub max_newton_iters: usize,
    pub rel_tol: f64,
    pub abs_tol: f64,
    /// Solve the Newton steps by CG preconditioned with AMS (`crate::pde::ams`) instead of the sparse factorization.
    /// Only used with the `Regularized` gauge (an SPD curl-curl plus mass system); falls back to the factorization
    /// when CG does not converge, and reports that in `EdgeStaticResult::linear_note`.
    pub ams_cg: bool,
}

impl<'a> EdgeStaticConfig<'a> {
    pub fn new(regions: &'a [EdgeRegionSpec]) -> Self {
        Self {
            regions,
            gauge: EdgeGauge::TreeCotree,
            dirichlet_a: &[],
            neumann_h: &[],
            elem_js: None,
            precomputed_f_j: None,
            js_fn: None,
            pm_dir_fn: None,
            max_newton_iters: 30,
            rel_tol: 1e-10,
            abs_tol: 1e-12,
            ams_cg: false,
        }
    }
}

struct EdgeLinearBasis {
    key: u64,
    a_pm: Vec<f64>,
    elem_b_pm: Vec<[f64; 3]>,
    a_unit: Vec<Vec<f64>>,
    elem_b_unit: Vec<Vec<[f64; 3]>>,
}

/// Reusable per-domain cache for repeated 3D magnetostatic $H(\text{curl})$ solves across steps:
/// caches `Tet4` element operators, spanning-tree gauge map, CSC pattern, symbolic/numeric
/// Cholesky/LU factor, warm-start potential, and (for linear materials) unit-current basis fields
/// for $O(N)$ linear superposition.
#[derive(Default)]
pub struct EdgeStaticCache {
    prep_key: u64,
    elem_caches: Vec<EdgeElemCache>,
    free_map: Vec<Option<usize>>,
    a_dir: Vec<f64>,
    n_free: usize,
    all_linear: bool,
    has_pm_or_nonzero_dir: bool,
    sparse_cache: EdgeRealSparseCache,
    last_a_edge: Vec<f64>,
    last_r0_norm: f64,
    linear_basis: Option<EdgeLinearBasis>,
}

impl EdgeStaticCache {
    pub fn invalidate(&mut self) {
        self.prep_key = 0;
        self.elem_caches.clear();
        self.free_map.clear();
        self.a_dir.clear();
        self.n_free = 0;
        self.all_linear = false;
        self.has_pm_or_nonzero_dir = false;
        self.sparse_cache.invalidate();
        self.last_a_edge.clear();
        self.last_r0_norm = 0.0;
        self.linear_basis = None;
    }

    /// Returns the purely magnetic inductance matrix $L_{ij} = \mathbf{f}_i^T \mathbf{a}_j$ [H]
    /// directly from the cached linear unit-current basis fields (zero extra sparse solves),
    /// or `None` when no matching linear basis is cached.
    pub fn linear_basis_inductance(&self, winding_f_units: &[Option<&[f64]>]) -> Option<Vec<Vec<f64>>> {
        let basis = self.linear_basis.as_ref()?;
        let nw = winding_f_units.len();
        if !self.all_linear || basis.a_unit.len() != nw {
            return None;
        }
        let mut lmat = vec![vec![0.0; nw]; nw];
        for i in 0..nw {
            let Some(fi) = winding_f_units[i] else { continue };
            for j in i..nw {
                if basis.a_unit[j].is_empty() || basis.a_unit[j].len() != fi.len() {
                    continue;
                }
                let lij: f64 = fi.iter().zip(&basis.a_unit[j]).map(|(f, a)| f * a).sum();
                lmat[i][j] = lij;
                lmat[j][i] = lij;
            }
        }
        Some(lmat)
    }

    fn compute_prep_key(
        mesh: &Mesh,
        edge_mesh: &EdgeMesh,
        materials: &[MagMaterial],
        cfg: &EdgeStaticConfig<'_>,
    ) -> u64 {
        let mut h = mix_edge_u64(mesh.nodes.len() as u64, mesh.elems.len() as u64);
        h = mix_edge_u64(h, edge_mesh.n_edges() as u64);
        h = mix_edge_u64(h, mesh.nodes.as_ptr() as usize as u64);
        h = mix_edge_u64(h, edge_mesh.edges.as_ptr() as usize as u64);
        let (gtag, eps) = match cfg.gauge {
            EdgeGauge::TreeCotree => (0u64, 0.0f64),
            EdgeGauge::Regularized { eps_rel } => (1u64, eps_rel.max(0.0)),
            EdgeGauge::TreeCotreePlusReg { eps_rel } => (2u64, eps_rel.max(0.0)),
        };
        h = mix_edge_u64(h, gtag);
        h = mix_edge_u64(h, eps.to_bits());
        h = mix_edge_u64(h, cfg.regions.len() as u64);
        for spec in cfg.regions {
            h = mix_edge_u64(h, spec.material_idx as u64);
            h = mix_edge_u64(h, spec.temp_c.to_bits());
            for v in spec.pm_dir {
                h = mix_edge_u64(h, v.to_bits());
            }
        }
        h = mix_edge_u64(h, materials.len() as u64);
        for mat in materials {
            h = mix_edge_u64(h, mat.bh.is_linear() as u64);
            h = mix_edge_u64(h, mat.bh.eval_nu_dnu(0.0).0.to_bits());
            h = mix_edge_u64(h, mat.k_stack.to_bits());
            h = mix_edge_u64(h, mat.pm.is_some() as u64);
        }
        h = mix_edge_u64(h, cfg.dirichlet_a.len() as u64);
        for bc in cfg.dirichlet_a {
            h = mix_edge_u64(h, bc.edge as u64);
            h = mix_edge_u64(h, bc.value.to_bits());
        }
        h
    }

    fn ensure_prepared(
        &mut self,
        mesh: &Mesh,
        edge_mesh: &EdgeMesh,
        materials: &[MagMaterial],
        cfg: &EdgeStaticConfig<'_>,
    ) -> Result<u64, String> {
        let key = Self::compute_prep_key(mesh, edge_mesh, materials, cfg);
        if self.prep_key == key && !self.elem_caches.is_empty() && self.free_map.len() == edge_mesh.n_edges() {
            return Ok(key);
        }
        let elem_caches = build_elem_caches(mesh, edge_mesh, materials, cfg.regions, cfg.pm_dir_fn)?;
        let (free_map, a_dir, n_free, _tree) = edge_free_map_static(edge_mesh, cfg.gauge, cfg.dirichlet_a)?;
        let all_linear = elem_caches.iter().all(|ec| materials[ec.mat_idx].bh.is_linear());
        let has_pm = elem_caches.iter().any(|ec| dot3(ec.br_vec, ec.br_vec) > 0.0);
        let has_dir = a_dir.iter().any(|&v| v != 0.0);
        self.prep_key = key;
        self.elem_caches = elem_caches;
        self.free_map = free_map;
        self.a_dir = a_dir;
        self.n_free = n_free;
        self.all_linear = all_linear;
        self.has_pm_or_nonzero_dir = has_pm || has_dir;
        self.sparse_cache.invalidate();
        self.last_a_edge.clear();
        self.last_r0_norm = 0.0;
        self.linear_basis = None;
        Ok(key)
    }
}

/// Result of `solve_edge_static`.
#[derive(Clone, Debug)]
pub struct EdgeStaticResult {
    /// Edge vector potential circulation DOFs $a_e = \int_{u\to v} \mathbf{A}\cdot d\mathbf{l}$ [Wb].
    pub a_edge: Vec<f64>,
    /// Constant element flux density $\mathbf{B} = \nabla\times\mathbf{A}$ [T].
    pub elem_b: Vec<[f64; 3]>,
    /// Element magnetic field $\mathbf{H} = \nu\mathbf{B} - \nu_{\text{rec}}\mathbf{B}_r$ [A/m].
    pub elem_h: Vec<[f64; 3]>,
    /// Volume-weighted nodal recovered $\mathbf{B}$ [T].
    pub node_b: Vec<[f64; 3]>,
    pub energy: f64,
    pub coenergy: f64,
    pub max_b: f64,
    pub newton_iters: usize,
    pub residual_norm: f64,
    pub n_dofs: usize,
    /// Note about the linear solver (e.g. the fallback from CG + AMS to the direct solver), for the run log.
    pub linear_note: Option<String>,
}

fn assemble_static_edge_rhs(
    mesh: &Mesh,
    caches: &[EdgeElemCache],
    n_edges: usize,
    elem_js: Option<&[[f64; 3]]>,
    js_fn: Option<&dyn Fn(u32, [f64; 3]) -> [f64; 3]>,
    neumann_h: &[EdgeNeumannFace],
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let mut f_j = vec![0.0; n_edges];
    if let Some(js_slice) = elem_js {
        if js_slice.len() != caches.len() {
            return Err(format!("elem_js length {} does not match element count {}", js_slice.len(), caches.len()));
        }
        for (ei, ec) in caches.iter().enumerate() {
            let js = js_slice[ei];
            if dot3(js, js) == 0.0 {
                continue;
            }
            for (m, &[ia, ib]) in TET_EDGES.iter().enumerate() {
                f_j[ec.edges[m]] += ec.signs[m] * (ec.vol / 4.0) * dot3(js, sub3(ec.grad[ib], ec.grad[ia]));
            }
        }
    } else if let Some(jf) = js_fn {
        for ec in caches {
            let xe: [[f64; 3]; 4] = std::array::from_fn(|k| mesh.nodes[ec.nodes[k]]);
            for (&lam, &w) in QUAD4_PTS.iter().zip(QUAD4_WTS.iter()) {
                let mut xq = [0.0; 3];
                for k in 0..4 {
                    xq = add3(xq, scale3(xe[k], lam[k]));
                }
                let js = jf(ec.reg, xq);
                if dot3(js, js) == 0.0 {
                    continue;
                }
                let dv = w * ec.vol;
                for (m, &[ia, ib]) in TET_EDGES.iter().enumerate() {
                    let wm = scale3(sub3(scale3(ec.grad[ib], lam[ia]), scale3(ec.grad[ia], lam[ib])), ec.signs[m]);
                    f_j[ec.edges[m]] += dv * dot3(js, wm);
                }
            }
        }
    }

    let mut f_neu = vec![0.0; n_edges];
    for nf in neumann_h {
        if nf.elem >= caches.len() {
            return Err(format!("Neumann element {} out of range", nf.elem));
        }
        let ec = &caches[nf.elem];
        let (n_area, _area, lam_c) = neumann_face_geom(mesh, ec, nf.face)?;
        let n_unit = unit_or_zero3(n_area);
        let area = norm3(n_area);
        let h_x_n = cross3(nf.h_ext, n_unit);
        for (m, &[ia, ib]) in TET_EDGES.iter().enumerate() {
            let wm = scale3(sub3(scale3(ec.grad[ib], lam_c[ia]), scale3(ec.grad[ia], lam_c[ib])), ec.signs[m]);
            f_neu[ec.edges[m]] += area * dot3(h_x_n, wm);
        }
    }
    Ok((f_j, f_neu))
}

fn edge_free_map_static(
    edge_mesh: &EdgeMesh,
    gauge: EdgeGauge,
    dirichlet_a: &[EdgeDirichletBc],
) -> Result<(Vec<Option<usize>>, Vec<f64>, usize, Option<SpanningTreeGauge>), String> {
    let n_edges = edge_mesh.n_edges();
    let mut is_dir = vec![false; n_edges];
    let mut a_init = vec![0.0; n_edges];
    for bc in dirichlet_a {
        if bc.edge >= n_edges {
            return Err(format!("Dirichlet edge {} out of bounds ({n_edges})", bc.edge));
        }
        is_dir[bc.edge] = true;
        a_init[bc.edge] = bc.value;
    }

    match gauge {
        EdgeGauge::TreeCotree | EdgeGauge::TreeCotreePlusReg { .. } => {
            let st = build_spanning_tree(edge_mesh, &is_dir);
            let n_free = st.n_cotree_dofs;
            let free_map = st.cotree_dof.clone();
            Ok((free_map, a_init, n_free, Some(st)))
        }
        EdgeGauge::Regularized { .. } => {
            let mut free_map = vec![None; n_edges];
            let mut n_free = 0usize;
            for ei in 0..n_edges {
                if !is_dir[ei] {
                    free_map[ei] = Some(n_free);
                    n_free += 1;
                }
            }
            Ok((free_map, a_init, n_free, None))
        }
    }
}

/// Solve 3D nonlinear magnetostatic $H(\text{curl})$ problem on `Tet4`.
pub fn solve_edge_static(
    mesh: &Mesh,
    edge_mesh: &EdgeMesh,
    materials: &[MagMaterial],
    cfg: &EdgeStaticConfig<'_>,
) -> Result<EdgeStaticResult, String> {
    let mut cache = EdgeStaticCache::default();
    solve_edge_static_cached(mesh, edge_mesh, materials, cfg, &mut cache)
}

/// Solve 3D nonlinear magnetostatic $H(\text{curl})$ problem on `Tet4`, reusing element matrices,
/// spanning-tree gauge, CSC pattern, symbolic/numeric factor, and warm-start potential stored in `cache`.
pub fn solve_edge_static_cached(
    mesh: &Mesh,
    edge_mesh: &EdgeMesh,
    materials: &[MagMaterial],
    cfg: &EdgeStaticConfig<'_>,
    cache: &mut EdgeStaticCache,
) -> Result<EdgeStaticResult, String> {
    let prep_key = cache.ensure_prepared(mesh, edge_mesh, materials, cfg)?;
    let n_edges = edge_mesh.n_edges();
    let eps_reg = match cfg.gauge {
        EdgeGauge::TreeCotree => 0.0,
        EdgeGauge::Regularized { eps_rel } | EdgeGauge::TreeCotreePlusReg { eps_rel } => eps_rel.max(0.0),
    };
    let caches = &cache.elem_caches;
    let free_map = &cache.free_map;
    let n_free = cache.n_free;
    let all_linear = cache.all_linear;
    let n_elems = caches.len();

    let (f_j_owned, f_neu) = if let Some(pf) = cfg.precomputed_f_j {
        if pf.len() != n_edges {
            return Err(format!("precomputed_f_j length {} does not match n_edges {n_edges}", pf.len()));
        }
        let (_, fn_v) = if cfg.neumann_h.is_empty() {
            (Vec::new(), vec![0.0; n_edges])
        } else {
            assemble_static_edge_rhs(mesh, caches, n_edges, None, None, cfg.neumann_h)?
        };
        (None, fn_v)
    } else {
        let (fj, fn_v) = assemble_static_edge_rhs(mesh, caches, n_edges, cfg.elem_js, cfg.js_fn, cfg.neumann_h)?;
        (Some(fj), fn_v)
    };
    let f_j: &[f64] = cfg.precomputed_f_j.unwrap_or_else(|| f_j_owned.as_deref().unwrap());

    // Warm-start free DOFs from previous solve while enforcing exact current Dirichlet/tree values.
    let mut a_edge = cache.a_dir.clone();
    if cache.last_a_edge.len() == n_edges {
        for (ei, fm) in free_map.iter().enumerate() {
            if fm.is_some() {
                a_edge[ei] = cache.last_a_edge[ei];
            }
        }
    }

    let l_dom = mesh_domain_diag(mesh);
    let l_dom2 = l_dom * l_dom;
    let assemble = |a_cur: &[f64], with_tangent: bool| -> (Vec<f64>, f64, Vec<Triplet<usize, usize, f64>>) {
        let eval_e = |ei: usize| -> ([f64; 6], [f64; 36], f64) {
            let ec = &caches[ei];
            let mat = &materials[ec.mat_idx];
            let mut ae = [0.0; 6];
            let mut b = [0.0; 3];
            for m in 0..6 {
                ae[m] = a_cur[ec.edges[m]];
                b = add3(b, scale3(ec.curls[m], ae[m]));
            }
            let b2 = dot3(b, b);
            let (nu, dnu, w_bh) = eval_mat_nu(mat, b2);
            let h = sub3(scale3(b, nu), scale3(ec.br_vec, ec.nu_rec));

            let mut re = [0.0; 6];
            let reg_coef = elem_reg_coef(ec, eps_reg, l_dom2);
            let mut reg_quad = 0.0;
            for m in 0..6 {
                let mut reg_m = 0.0;
                if reg_coef > 0.0 {
                    for n in 0..6 {
                        reg_m += reg_coef * ec.mass[m][n] * ae[n];
                    }
                    reg_quad += ae[m] * reg_m;
                }
                re[m] = ec.vol * dot3(h, ec.curls[m]) + reg_m;
            }
            let obj_e = ec.vol * (w_bh - ec.nu_rec * dot3(ec.br_vec, b)) + 0.5 * reg_quad;

            let mut ke = [0.0; 36];
            if with_tangent {
                let dh_db = nu + 2.0 * b2 * dnu;
                let dnu_eff = if dh_db < 0.05 * nu { (0.05 * nu - nu) / (2.0 * b2.max(1e-30)) } else { dnu };
                let d_nu = [
                    [nu + 2.0 * dnu_eff * b[0] * b[0], 2.0 * dnu_eff * b[0] * b[1], 2.0 * dnu_eff * b[0] * b[2]],
                    [2.0 * dnu_eff * b[1] * b[0], nu + 2.0 * dnu_eff * b[1] * b[1], 2.0 * dnu_eff * b[1] * b[2]],
                    [2.0 * dnu_eff * b[2] * b[0], 2.0 * dnu_eff * b[2] * b[1], nu + 2.0 * dnu_eff * b[2] * b[2]],
                ];
                for m in 0..6 {
                    let cm = ec.curls[m];
                    let dcm = [
                        d_nu[0][0] * cm[0] + d_nu[0][1] * cm[1] + d_nu[0][2] * cm[2],
                        d_nu[1][0] * cm[0] + d_nu[1][1] * cm[1] + d_nu[1][2] * cm[2],
                        d_nu[2][0] * cm[0] + d_nu[2][1] * cm[1] + d_nu[2][2] * cm[2],
                    ];
                    for n in m..6 {
                        let val = ec.vol * dot3(dcm, ec.curls[n]) + reg_coef * ec.mass[m][n];
                        ke[m * 6 + n] = val;
                        ke[n * 6 + m] = val;
                    }
                }
            }
            (re, ke, obj_e)
        };

        let outs: Vec<([f64; 6], [f64; 36], f64)> = if n_elems >= 256 && crate::exec::thread_budget() > 1 {
            crate::exec::run_with_budget(|| (0..n_elems).into_par_iter().map(eval_e).collect())
        } else {
            (0..n_elems).map(eval_e).collect()
        };

        let mut r_free = vec![0.0; n_free];
        let mut obj = 0.0;
        for ei in 0..n_edges {
            if let Some(d) = free_map[ei] {
                let f_tot = f_j[ei] + f_neu[ei];
                r_free[d] -= f_tot;
                obj -= f_tot * a_cur[ei];
            }
        }
        let mut trips = if with_tangent { Vec::with_capacity(n_elems * 36) } else { Vec::new() };
        for (ei, (re, ke, obj_e)) in outs.iter().enumerate() {
            obj += *obj_e;
            let ec = &caches[ei];
            for m in 0..6 {
                if let Some(dm) = free_map[ec.edges[m]] {
                    r_free[dm] += re[m];
                    if with_tangent {
                        for n in 0..6 {
                            if let Some(dn) = free_map[ec.edges[n]] {
                                trips.push(Triplet::new(dm, dn, ke[m * 6 + n]));
                            }
                        }
                    }
                }
            }
        }
        (r_free, obj, trips)
    };

    let f_rhs_norm: f64 = free_map
        .iter()
        .enumerate()
        .filter_map(|(ei, fm)| fm.map(|_| (f_j[ei] + f_neu[ei]).powi(2)))
        .sum::<f64>()
        .sqrt();
    let prev_r0_norm = cache.last_r0_norm;
    let sparse_cache = &mut cache.sparse_cache;
    let mut r0_norm = 0.0;
    let mut final_res_norm = 0.0;
    let mut iters_done = 0usize;
    let mut use_ams = cfg.ams_cg && matches!(cfg.gauge, EdgeGauge::Regularized { .. });
    let mut linear_note: Option<String> = None;

    if n_free > 0 {
        let mut cached_res: Option<(Vec<f64>, f64)> = None;
        let mut chord_streak = 0usize;
        for it in 0..cfg.max_newton_iters.max(1) {
            // Lazy tangent: evaluate residual-only first (or reuse post-line-search residual).
            let (r_cur, obj_cur) = match cached_res.take() {
                Some(pair) => pair,
                None => {
                    let (r, o, _) = assemble(&a_edge, false);
                    (r, o)
                }
            };
            let r_norm = r_cur.iter().map(|v| v * v).sum::<f64>().sqrt();
            if it == 0 {
                r0_norm = r_norm.max(f_rhs_norm).max(prev_r0_norm).max(1e-30);
            }
            final_res_norm = r_norm;
            let res_target = cfg.rel_tol * r0_norm + cfg.abs_tol;
            if r_norm <= res_target {
                iters_done = it;
                break;
            }

            // Chord / modified Newton: reuse cached Cholesky/LU factor across iterations and steps
            // while contraction remains rapid (< 0.3) or for linear problems (1 backsolve).
            if !use_ams && chord_streak < 8 && sparse_cache.has_numeric(n_free, prep_key) {
                let neg_r: Vec<f64> = r_cur.iter().map(|v| -v).collect();
                if let Some(da_free) = sparse_cache.solve_cached_numeric_only(n_free, prep_key, &neg_r) {
                    let mut a_try = a_edge.clone();
                    let mut dnorm2 = 0.0;
                    for (ei, fm) in free_map.iter().enumerate() {
                        if let Some(d) = *fm {
                            let v = da_free[d];
                            a_try[ei] += v;
                            dnorm2 += v * v;
                        }
                    }
                    let (r_t, obj_t, _) = assemble(&a_try, false);
                    let r_t_norm = r_t.iter().map(|v| v * v).sum::<f64>().sqrt();
                    if r_t_norm <= 0.3 * r_norm || r_t_norm <= res_target || (all_linear && r_t_norm <= res_target.max(1e-8 * r0_norm)) {
                        let a_norm = a_edge.iter().map(|v| v * v).sum::<f64>().sqrt();
                        let dnorm = dnorm2.sqrt();
                        a_edge = a_try;
                        iters_done = it + 1;
                        final_res_norm = r_t_norm;
                        chord_streak += 1;
                        if r_t_norm <= res_target
                            || dnorm <= cfg.rel_tol * (a_norm + 1e-15)
                            || (all_linear && r_t_norm <= res_target.max(1e-8 * r0_norm))
                        {
                            break;
                        }
                        cached_res = Some((r_t, obj_t));
                        continue;
                    }
                }
            }

            let (r_free, obj0, trips) = assemble(&a_edge, true);
            let _ = obj_cur;
            let neg_r: Vec<f64> = r_free.iter().map(|v| -v).collect();
            let ams = if use_ams {
                Some(ams_solve(
                    mesh,
                    edge_mesh,
                    free_map,
                    n_free,
                    &trips,
                    &neg_r,
                    res_target,
                    Some((caches, eps_reg, l_dom2, 0.0)),
                ))
            } else {
                None
            };
            let da_free = match ams {
                Some(Ok(x)) => x,
                Some(Err(e)) => {
                    // keep the direct solver for the remaining Newton steps
                    use_ams = false;
                    linear_note =
                        Some(format!("CG + AMS failed ({e}); the edge system is solved by the direct solver instead"));
                    solve_real_spd_or_lu_cached(n_free, &trips, &neg_r, sparse_cache, Some(prep_key))?
                }
                None => solve_real_spd_or_lu_cached(n_free, &trips, &neg_r, sparse_cache, Some(prep_key))?,
            };

            let mut da_full = vec![0.0; n_edges];
            let mut slope = 0.0;
            let mut dnorm2 = 0.0;
            for (ei, fm) in free_map.iter().enumerate() {
                if let Some(d) = *fm {
                    let v = da_free[d];
                    da_full[ei] = v;
                    slope += r_free[d] * v;
                    dnorm2 += v * v;
                }
            }
            let a_norm = a_edge.iter().map(|v| v * v).sum::<f64>().sqrt();
            let dnorm = dnorm2.sqrt();

            let mut alpha = 1.0;
            let mut a_next = a_edge.clone();
            let mut accepted_state: Option<(Vec<f64>, f64)> = None;
            let near_plateau = slope.abs() <= 1e-13 * (obj0.abs() + 1e-30);
            if !near_plateau {
                for _ in 0..16 {
                    for i in 0..n_edges {
                        a_next[i] = a_edge[i] + alpha * da_full[i];
                    }
                    let (r_t, obj_t, _) = assemble(&a_next, false);
                    let r_t_norm = r_t.iter().map(|v| v * v).sum::<f64>().sqrt();
                    if obj_t <= obj0 + 1e-4 * alpha * slope || (alpha == 1.0 && r_t_norm <= 0.5 * r_norm) {
                        accepted_state = Some((r_t, obj_t));
                        break;
                    }
                    alpha *= 0.5;
                }
            } else {
                for i in 0..n_edges {
                    a_next[i] = a_edge[i] + da_full[i];
                }
            }
            a_edge = a_next;
            iters_done = it + 1;
            chord_streak = 0;

            let step_res_guard = (cfg.rel_tol * 1e2).min(1e-3) * r0_norm;
            if let Some((ref r_chk, _)) = accepted_state {
                let r_chk_norm = r_chk.iter().map(|v| v * v).sum::<f64>().sqrt();
                final_res_norm = r_chk_norm;
                if r_chk_norm <= res_target
                    || (dnorm <= cfg.rel_tol * (a_norm + 1e-15) && r_chk_norm <= step_res_guard)
                    || (all_linear && alpha == 1.0 && r_chk_norm <= res_target.max(1e-8 * r0_norm))
                {
                    break;
                }
            } else if dnorm <= cfg.rel_tol * (a_norm + 1e-15) || (all_linear && alpha == 1.0) {
                let (r_chk, _, _) = assemble(&a_edge, false);
                let r_chk_norm = r_chk.iter().map(|v| v * v).sum::<f64>().sqrt();
                final_res_norm = r_chk_norm;
                if (dnorm <= cfg.rel_tol * (a_norm + 1e-15) && r_chk_norm <= step_res_guard)
                    || r_chk_norm <= res_target.max(1e-8 * r0_norm)
                {
                    break;
                }
            }
            cached_res = accepted_state;
            if it + 1 == cfg.max_newton_iters && cached_res.is_none() {
                let (r_chk, _, _) = assemble(&a_edge, false);
                final_res_norm = r_chk.iter().map(|v| v * v).sum::<f64>().sqrt();
            }
        }
    }

    cache.last_a_edge = a_edge.clone();
    cache.last_r0_norm = r0_norm;

    let mut elem_b = Vec::with_capacity(n_elems);
    let mut elem_h = Vec::with_capacity(n_elems);
    let mut energy = 0.0;
    let mut coenergy = 0.0;
    let mut max_b = 0.0f64;

    for ec in caches {
        let mat = &materials[ec.mat_idx];
        let mut b = [0.0; 3];
        for m in 0..6 {
            b = add3(b, scale3(ec.curls[m], a_edge[ec.edges[m]]));
        }
        let b2 = dot3(b, b);
        let (nu, _, w_bh) = eval_mat_nu(mat, b2);
        let h = sub3(scale3(b, nu), scale3(ec.br_vec, ec.nu_rec));
        let w_e = if mat.pm.is_some() { mat.bh.energy_density(norm3(sub3(b, ec.br_vec))) } else { w_bh };
        let co_e = mat.bh.coenergy_density(norm3(h)) + dot3(ec.br_vec, h);
        energy += ec.vol * w_e;
        coenergy += ec.vol * co_e;
        max_b = max_b.max(norm3(b));
        elem_b.push(b);
        elem_h.push(h);
    }

    let node_b = recover_node_b_tet4(mesh, &elem_b);
    Ok(EdgeStaticResult {
        a_edge,
        elem_b,
        elem_h,
        node_b,
        energy,
        coenergy,
        max_b,
        newton_iters: iters_done,
        residual_norm: final_res_norm,
        n_dofs: n_free,
        linear_note,
    })
}

/// Solves a 3D magnetostatic `H(curl)` domain driven by `winding_currents` with precomputed
/// unit-current load vectors `winding_f_units`, reusing `cache` across steps.
///
/// For purely linear materials (`all_linear`), pre-solves one unit-current basis field `A_w` per
/// winding (plus the zero-current permanent-magnet / Dirichlet baseline `A_pm`) once using a single
/// sparse factorization, then superposes `A = A_pm + sum_w I_w * A_w` in $O(N)$ on subsequent steps.
pub fn solve_edge_static_with_windings_cached(
    mesh: &Mesh,
    edge_mesh: &EdgeMesh,
    materials: &[MagMaterial],
    cfg: &EdgeStaticConfig<'_>,
    winding_f_units: &[Option<&[f64]>],
    winding_currents: &[f64],
    cache: &mut EdgeStaticCache,
) -> Result<EdgeStaticResult, String> {
    let prep_key = cache.ensure_prepared(mesh, edge_mesh, materials, cfg)?;
    let n_edges = edge_mesh.n_edges();
    let n_elems = cache.elem_caches.len();
    let n_free = cache.n_free;
    let can_superpose = cache.all_linear
        && !cfg.ams_cg
        && cfg.neumann_h.is_empty()
        && cfg.js_fn.is_none()
        && n_free > 0
        && winding_f_units.len() == winding_currents.len()
        && winding_f_units.iter().all(|opt| opt.is_none_or(|s| s.len() == n_edges));

    if can_superpose {
        let mut basis_key = mix_edge_u64(prep_key, winding_f_units.len() as u64);
        for (wi, fu_opt) in winding_f_units.iter().enumerate() {
            basis_key = mix_edge_u64(basis_key, (wi as u64) << 1 | fu_opt.is_some() as u64);
            if let Some(fu) = fu_opt {
                basis_key = mix_edge_u64(basis_key, fu.as_ptr() as usize as u64);
            }
        }

        if cache.linear_basis.as_ref().is_none_or(|b| b.key != basis_key) {
            let eps_reg = match cfg.gauge {
                EdgeGauge::TreeCotree => 0.0,
                EdgeGauge::Regularized { eps_rel } | EdgeGauge::TreeCotreePlusReg { eps_rel } => eps_rel.max(0.0),
            };
            let l_dom = mesh_domain_diag(mesh);
            let l_dom2 = l_dom * l_dom;
            let caches = &cache.elem_caches;
            let free_map = &cache.free_map;

            // Assemble linear curl-curl (+ regularization) stiffness once and zero-current PM/Dirichlet RHS.
            let mut trips = Vec::with_capacity(n_elems * 36);
            let mut rhs_pm = vec![0.0; n_free];
            for ec in caches {
                let (nu_lin, _, _) = eval_mat_nu(&materials[ec.mat_idx], 0.0);
                let reg_coef = elem_reg_coef(ec, eps_reg, l_dom2);
                let has_br = dot3(ec.br_vec, ec.br_vec) > 0.0;
                for m in 0..6 {
                    let em = ec.edges[m];
                    let dm_opt = free_map[em];
                    if let Some(dm) = dm_opt {
                        if has_br {
                            rhs_pm[dm] += ec.vol * ec.nu_rec * dot3(ec.br_vec, ec.curls[m]);
                        }
                        for n in 0..6 {
                            let en = ec.edges[n];
                            let k_mn = nu_lin * ec.vol * dot3(ec.curls[m], ec.curls[n]) + reg_coef * ec.mass[m][n];
                            if let Some(dn) = free_map[en] {
                                trips.push(Triplet::new(dm, dn, k_mn));
                            } else if cache.a_dir[en] != 0.0 {
                                rhs_pm[dm] -= k_mn * cache.a_dir[en];
                            }
                        }
                    }
                }
            }

            // Factor once and compute zero-current baseline `a_pm`.
            let a_pm_free =
                solve_real_spd_or_lu_cached(n_free, &trips, &rhs_pm, &mut cache.sparse_cache, Some(prep_key))?;
            let mut a_pm = cache.a_dir.clone();
            if cache.has_pm_or_nonzero_dir {
                for (ei, fm) in free_map.iter().enumerate() {
                    if let Some(d) = *fm {
                        a_pm[ei] = a_pm_free[d];
                    }
                }
            }
            let compute_elem_b = |a_vec: &[f64]| -> Vec<[f64; 3]> {
                let mut eb = Vec::with_capacity(n_elems);
                for ec in caches {
                    let mut b = [0.0; 3];
                    for m in 0..6 {
                        b = add3(b, scale3(ec.curls[m], a_vec[ec.edges[m]]));
                    }
                    eb.push(b);
                }
                eb
            };
            let elem_b_pm = if cache.has_pm_or_nonzero_dir { compute_elem_b(&a_pm) } else { vec![[0.0; 3]; n_elems] };

            let mut a_unit = Vec::with_capacity(winding_f_units.len());
            let mut elem_b_unit = Vec::with_capacity(winding_f_units.len());
            for fu_opt in winding_f_units {
                if let Some(fu) = fu_opt {
                    let mut rhs_w = vec![0.0; n_free];
                    for (ei, fm) in free_map.iter().enumerate() {
                        if let Some(d) = *fm {
                            rhs_w[d] = fu[ei];
                        }
                    }
                    let a_w_free = cache
                        .sparse_cache
                        .solve_cached_numeric_only(n_free, prep_key, &rhs_w)
                        .ok_or_else(|| "3D edge linear basis backsolve missing cached factor".to_string())?;
                    let mut a_w = vec![0.0; n_edges];
                    for (ei, fm) in free_map.iter().enumerate() {
                        if let Some(d) = *fm {
                            a_w[ei] = a_w_free[d];
                        }
                    }
                    elem_b_unit.push(compute_elem_b(&a_w));
                    a_unit.push(a_w);
                } else {
                    a_unit.push(Vec::new());
                    elem_b_unit.push(Vec::new());
                }
            }
            cache.linear_basis = Some(EdgeLinearBasis { key: basis_key, a_pm, elem_b_pm, a_unit, elem_b_unit });
        }

        let basis = cache.linear_basis.as_ref().unwrap();
        let mut a_edge = basis.a_pm.clone();
        let mut elem_b = basis.elem_b_pm.clone();
        for (w, &cur) in winding_currents.iter().enumerate() {
            if cur == 0.0 || basis.a_unit[w].is_empty() {
                continue;
            }
            for (dst, &aw) in a_edge.iter_mut().zip(&basis.a_unit[w]) {
                *dst += cur * aw;
            }
            for (dst, &bw) in elem_b.iter_mut().zip(&basis.elem_b_unit[w]) {
                dst[0] += cur * bw[0];
                dst[1] += cur * bw[1];
                dst[2] += cur * bw[2];
            }
        }

        let caches = &cache.elem_caches;
        let mut elem_h = Vec::with_capacity(n_elems);
        let mut energy = 0.0;
        let mut coenergy = 0.0;
        let mut max_b = 0.0f64;
        for (ei, ec) in caches.iter().enumerate() {
            let mat = &materials[ec.mat_idx];
            let b = elem_b[ei];
            let b2 = dot3(b, b);
            let (nu, _, w_bh) = eval_mat_nu(mat, b2);
            let h = sub3(scale3(b, nu), scale3(ec.br_vec, ec.nu_rec));
            let w_e = if mat.pm.is_some() { mat.bh.energy_density(norm3(sub3(b, ec.br_vec))) } else { w_bh };
            let co_e = mat.bh.coenergy_density(norm3(h)) + dot3(ec.br_vec, h);
            energy += ec.vol * w_e;
            coenergy += ec.vol * co_e;
            max_b = max_b.max(norm3(b));
            elem_h.push(h);
        }
        cache.last_a_edge = a_edge.clone();
        let node_b = recover_node_b_tet4(mesh, &elem_b);
        return Ok(EdgeStaticResult {
            a_edge,
            elem_b,
            elem_h,
            node_b,
            energy,
            coenergy,
            max_b,
            newton_iters: 1,
            residual_norm: 0.0,
            n_dofs: n_free,
            linear_note: None,
        });
    }

    // Nonlinear iron (or AMS/Neumann): combine precomputed unit load vectors when all windings provide them.
    if cfg.precomputed_f_j.is_none()
        && winding_f_units.len() == winding_currents.len()
        && winding_f_units.iter().all(|opt| opt.is_some_and(|s| s.len() == n_edges))
    {
        let mut f_j = vec![0.0; n_edges];
        for (w, &cur) in winding_currents.iter().enumerate() {
            if cur != 0.0
                && let Some(fu) = winding_f_units[w]
            {
                for (dst, &fv) in f_j.iter_mut().zip(fu) {
                    *dst += cur * fv;
                }
            }
        }
        let cfg_with_fj = EdgeStaticConfig { precomputed_f_j: Some(&f_j), elem_js: None, ..*cfg };
        return solve_edge_static_cached(mesh, edge_mesh, materials, &cfg_with_fj, cache);
    }

    solve_edge_static_cached(mesh, edge_mesh, materials, cfg, cache)
}

/// Precomputes the static edge-element Galerkin load vector $\mathbf{f}_k$ [m²·A/A = m²] for
/// a unit element current density field `unit_js` [A/m² per A], allowing both transient RHS
/// scaling ($\mathbf{f}_J = \sum_k I_k \mathbf{f}_k$) and flux linkage evaluation
/// ($\Psi_k = \mathbf{f}_k \cdot \mathbf{a}$) in O(n_edges) without rebuilding element caches.
pub fn edge_unit_load_vector(mesh: &Mesh, edge_mesh: &EdgeMesh, unit_js: &[[f64; 3]]) -> Result<Vec<f64>, String> {
    if mesh.shape != ElemShape::Tet4 {
        return Err(format!("edge_unit_load_vector requires a Tet4 mesh, got {:?}", mesh.shape));
    }
    if unit_js.len() != mesh.elems.len() {
        return Err(format!("unit_js length {} does not match element count {}", unit_js.len(), mesh.elems.len()));
    }
    let mut f_j = vec![0.0; edge_mesh.n_edges()];
    for (ei, &js) in unit_js.iter().enumerate() {
        if dot3(js, js) == 0.0 {
            continue;
        }
        let e = &mesh.elems[ei];
        let xe: [[f64; 3]; 4] = std::array::from_fn(|k| mesh.nodes[e[k] as usize]);
        let (grad, vol) = tet4_grad_vol(xe)?;
        let edges = edge_mesh.elem_edges[ei];
        let signs = edge_mesh.elem_edge_signs[ei];
        for (m, &[ia, ib]) in TET_EDGES.iter().enumerate() {
            f_j[edges[m]] += signs[m] * (vol / 4.0) * dot3(js, sub3(grad[ib], grad[ia]));
        }
    }
    Ok(f_j)
}

/// Flux linkages $\Psi_k = \int \mathbf{A}\cdot\mathbf{J}_k\,dV = \sum_e a_e f_{k,e}$ [Wb] of current densities `unit_js[k]`
/// (per element, [A/m² per A of terminal current], turns included) for the edge solution `a_edge`, with `f_k` the Galerkin load
/// vector of `unit_js[k]` (the right-hand side `solve_edge_static` assembles). The energy of a linear problem is
/// $W = \tfrac12 \sum_k I_k \Psi_k$, so a single winding has $L = \Psi / I = 2W / I^2$. A `None` entry gives 0.
pub fn edge_unit_load_dots(
    mesh: &Mesh,
    edge_mesh: &EdgeMesh,
    _materials: &[MagMaterial],
    _regions: &[EdgeRegionSpec],
    unit_js: &[Option<&[[f64; 3]]>],
    a_edge: &[f64],
) -> Result<Vec<f64>, String> {
    let n_edges = edge_mesh.n_edges();
    if a_edge.len() != n_edges {
        return Err(format!("edge solution has {} entries for {n_edges} edges", a_edge.len()));
    }
    unit_js
        .iter()
        .map(|js| match js {
            Some(js) => {
                let f_j = edge_unit_load_vector(mesh, edge_mesh, js)?;
                Ok(f_j.iter().zip(a_edge).map(|(f, a)| f * a).sum())
            }
            None => Ok(0.0),
        })
        .collect()
}

/// One Newton / linear step `A x = rhs` over the free edges by CG + AMS, with optional warm-start `x_init`.
/// When `grad_op_spec = Some((caches, eps_reg, l_dom2, inv_dt))`, assembles the exact cancellation-free
/// $P_1$ scalar Laplacian $G^T M_\beta G$ directly from `ec.k_vv` instead of computing `G^T A G` numerically.
#[allow(clippy::too_many_arguments)]
fn ams_solve_with_init(
    mesh: &Mesh,
    edge_mesh: &EdgeMesh,
    free_map: &[Option<usize>],
    n_free: usize,
    trips: &[Triplet<usize, usize, f64>],
    rhs: &[f64],
    x_init: Option<&[f64]>,
    res_target: f64,
    grad_op_spec: Option<(&[EdgeElemCache], f64, f64, f64)>,
) -> Result<Vec<f64>, String> {
    let mut rows = vec![[0u32; 2]; n_free];
    let mut vertex_free = vec![true; edge_mesh.n_nodes];
    for (ei, fm) in free_map.iter().enumerate() {
        let e = edge_mesh.edges[ei];
        match fm {
            Some(d) => rows[*d] = e,
            None => {
                vertex_free[e[0] as usize] = false;
                vertex_free[e[1] as usize] = false;
            }
        }
    }
    let t: Vec<(usize, usize, f64)> = trips.iter().map(|t| (t.row, t.col, t.val)).collect();
    let ag_csr = if let Some((caches, eps_reg, l_dom2, inv_dt)) = grad_op_spec {
        let mut col_of = vec![usize::MAX; vertex_free.len()];
        let mut n_vf = 0usize;
        for (v, &f) in vertex_free.iter().enumerate() {
            if f {
                col_of[v] = n_vf;
                n_vf += 1;
            }
        }
        if n_vf > 0 {
            let mut g_trips = Vec::with_capacity(caches.len() * 16);
            for ec in caches {
                let beta_reg = elem_reg_coef(ec, eps_reg, l_dom2);
                let beta_sig = if inv_dt > 0.0 { ec.sigma * inv_dt } else { 0.0 };
                let beta_e = (beta_reg + beta_sig).max(1e-9 * ec.k_curl_over_mass);
                for li in 0..4 {
                    let ci = col_of[ec.nodes[li]];
                    if ci == usize::MAX {
                        continue;
                    }
                    for lj in 0..4 {
                        let cj = col_of[ec.nodes[lj]];
                        if cj != usize::MAX {
                            g_trips.push((ci, cj, beta_e * ec.k_vv[li][lj]));
                        }
                    }
                }
            }
            Some(crate::pde::sparse::CsrMatrix::from_triplets(n_vf, n_vf, &g_trips)?)
        } else {
            None
        }
    } else {
        None
    };
    let mut x = match x_init {
        Some(x0) if x0.len() == n_free => x0.to_vec(),
        _ => vec![0.0; n_free],
    };
    let rhs_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt();
    let atol = (0.1 * res_target).max(8.0 * f64::EPSILON * rhs_norm);
    let opts =
        crate::pde::krylov::SolverOptions { rtol: 0.0, atol, max_iter: 1000, history: false, ..Default::default() };
    match crate::pde::ams::solve_edge_system_cg_with_grad_op(
        &rows,
        &vertex_free,
        &mesh.nodes,
        3,
        &t,
        ag_csr.as_ref(),
        rhs,
        &mut x,
        &opts,
        &Default::default(),
    ) {
        Ok(_) => Ok(x),
        Err(e) => {
            // CG leaves its best iterate in `x`: accept it when its true residual already meets the Newton target
            let mut res = rhs.to_vec();
            for tr in trips {
                res[tr.row] -= tr.val * x[tr.col];
            }
            let res_norm = res.iter().map(|v| v * v).sum::<f64>().sqrt();
            if res_norm.is_finite() && res_norm <= res_target { Ok(x) } else { Err(e) }
        }
    }
}

/// One Newton step `A x = rhs` over the free edges by CG + AMS.
#[allow(clippy::too_many_arguments)]
fn ams_solve(
    mesh: &Mesh,
    edge_mesh: &EdgeMesh,
    free_map: &[Option<usize>],
    n_free: usize,
    trips: &[Triplet<usize, usize, f64>],
    rhs: &[f64],
    res_target: f64,
    grad_op_spec: Option<(&[EdgeElemCache], f64, f64, f64)>,
) -> Result<Vec<f64>, String> {
    ams_solve_with_init(mesh, edge_mesh, free_map, n_free, trips, rhs, None, res_target, grad_op_spec)
}

// ==============================================================================
// 2. Time-Harmonic MQS (Complex A-V)
// ==============================================================================

/// Configuration for `solve_edge_harmonic`.
pub struct EdgeHarmonicConfig<'a> {
    pub freq_hz: f64,
    pub regions: &'a [EdgeRegionSpec],
    pub gauge: EdgeGauge,
    pub dirichlet_a: &'a [EdgeDirichletComplexBc],
    pub dirichlet_v: &'a [VoltageDirichletComplexBc],
    pub neumann_h: &'a [EdgeNeumannComplexFace],
    /// Complex element current density $\tilde{\mathbf{J}}_s$ [A/m²] (if provided).
    pub elem_js: Option<&'a [[Complex64; 3]]>,
    /// Real element current density $\mathbf{J}_s$ [A/m²] (used if `elem_js` is `None`).
    pub elem_js_real: Option<&'a [[f64; 3]]>,
    pub pm_dir_fn: Option<&'a dyn Fn(u32, [f64; 3]) -> [f64; 3]>,
    /// Ground one voltage node in any connected conducting component that has no `dirichlet_v` BC.
    pub ground_unpinned_conductors: bool,
}

impl<'a> EdgeHarmonicConfig<'a> {
    pub fn new(freq_hz: f64, regions: &'a [EdgeRegionSpec]) -> Self {
        Self {
            freq_hz,
            regions,
            gauge: EdgeGauge::TreeCotree,
            dirichlet_a: &[],
            dirichlet_v: &[],
            neumann_h: &[],
            elem_js: None,
            elem_js_real: None,
            pm_dir_fn: None,
            ground_unpinned_conductors: true,
        }
    }
}

/// Result of `solve_edge_harmonic`.
#[derive(Clone, Debug)]
pub struct EdgeHarmonicResult {
    pub a_edge: Vec<Complex64>,
    pub v_node: Vec<Complex64>,
    pub elem_b: Vec<[Complex64; 3]>,
    pub elem_h: Vec<[Complex64; 3]>,
    /// Induced eddy current density $\tilde{\mathbf{J}}_e = -\sigma(j\omega\tilde{\mathbf{A}} + \nabla\tilde{V})$ at element centroid [A/m²].
    pub elem_je: Vec<[Complex64; 3]>,
    /// Time-averaged Joule eddy power density per element [W/m³].
    pub elem_loss_density: Vec<f64>,
    /// Total time-averaged eddy-current Joule loss [W].
    pub total_eddy_loss: f64,
    /// Time-averaged stored magnetic energy $\frac{1}{4}\int \nu |\tilde{\mathbf{B}}|^2 d\Omega$ [J].
    pub stored_energy_avg: f64,
    pub max_b: f64,
    pub n_dofs: usize,
}

fn prepare_conductor_voltage_map(
    n_nodes: usize,
    caches: &[EdgeElemCache],
    dirichlet_v: &[VoltageDirichletComplexBc],
    ground_unpinned: bool,
) -> Result<(Vec<bool>, Vec<bool>, Vec<Complex64>, Vec<Option<usize>>, usize), String> {
    let mut is_cond_node = vec![false; n_nodes];
    for ec in caches {
        if ec.sigma > 0.0 {
            for &ni in &ec.nodes {
                is_cond_node[ni] = true;
            }
        }
    }

    let mut is_v_fixed_cond = vec![false; n_nodes];
    let mut v_fixed_val = vec![Complex64::new(0.0, 0.0); n_nodes];
    for bc in dirichlet_v {
        let i = bc.node as usize;
        if i >= n_nodes {
            return Err(format!("Voltage Dirichlet node {i} out of bounds ({n_nodes})"));
        }
        if is_cond_node[i] {
            is_v_fixed_cond[i] = true;
            v_fixed_val[i] = bc.value;
        }
    }

    if ground_unpinned {
        let mut parent = crate::dsu::Dsu::new(n_nodes);
        for ec in caches {
            if ec.sigma > 0.0 {
                for &ni in &ec.nodes[1..] {
                    parent.union(ni, ec.nodes[0]);
                }
            }
        }
        let mut has_pin: BTreeMap<usize, bool> = BTreeMap::new();
        let mut rep: BTreeMap<usize, usize> = BTreeMap::new();
        for i in 0..n_nodes {
            if !is_cond_node[i] {
                continue;
            }
            let r = parent.find(i);
            rep.entry(r).or_insert(i);
            let e = has_pin.entry(r).or_insert(false);
            if is_v_fixed_cond[i] {
                *e = true;
            }
        }
        for (r, pinned) in has_pin {
            if !pinned {
                let pnode = rep[&r];
                is_v_fixed_cond[pnode] = true;
                v_fixed_val[pnode] = Complex64::new(0.0, 0.0);
            }
        }
    }

    let mut v_free_map = vec![None; n_nodes];
    let mut n_v_free = 0usize;
    for i in 0..n_nodes {
        if is_cond_node[i] && !is_v_fixed_cond[i] {
            v_free_map[i] = Some(n_v_free);
            n_v_free += 1;
        }
    }
    Ok((is_cond_node, is_v_fixed_cond, v_fixed_val, v_free_map, n_v_free))
}

/// Solve linear time-harmonic 3D MQS ($\mathbf{A}$–$V$) system via complex `faer` sparse LU.
pub fn solve_edge_harmonic(
    mesh: &Mesh,
    edge_mesh: &EdgeMesh,
    materials: &[MagMaterial],
    cfg: &EdgeHarmonicConfig<'_>,
) -> Result<EdgeHarmonicResult, String> {
    let mut cache = EdgeHarmonicCache::default();
    solve_edge_harmonic_cached(mesh, edge_mesh, materials, cfg, &mut cache)
}

fn compute_harmonic_prep_key(
    mesh: &Mesh,
    edge_mesh: &EdgeMesh,
    materials: &[MagMaterial],
    cfg: &EdgeHarmonicConfig<'_>,
) -> u64 {
    let mut h = mix_edge_u64(mesh.nodes.len() as u64, mesh.elems.len() as u64);
    h = mix_edge_u64(h, edge_mesh.n_edges() as u64);
    h = mix_edge_u64(h, mesh.nodes.as_ptr() as usize as u64);
    h = mix_edge_u64(h, edge_mesh.edges.as_ptr() as usize as u64);
    h = mix_edge_u64(h, cfg.ground_unpinned_conductors as u64);
    let (gtag, eps) = match cfg.gauge {
        EdgeGauge::TreeCotree => (0u64, 0.0f64),
        EdgeGauge::Regularized { eps_rel } => (1u64, eps_rel.max(0.0)),
        EdgeGauge::TreeCotreePlusReg { eps_rel } => (2u64, eps_rel.max(0.0)),
    };
    h = mix_edge_u64(h, gtag);
    h = mix_edge_u64(h, eps.to_bits());
    h = mix_edge_u64(h, cfg.regions.len() as u64);
    for spec in cfg.regions {
        h = mix_edge_u64(h, spec.material_idx as u64);
        h = mix_edge_u64(h, spec.temp_c.to_bits());
        for v in spec.pm_dir {
            h = mix_edge_u64(h, v.to_bits());
        }
    }
    h = mix_edge_u64(h, materials.len() as u64);
    for mat in materials {
        h = mix_edge_u64(h, mat.bh.eval_nu_dnu(0.0).0.to_bits());
        h = mix_edge_u64(h, mat.sigma_at(20.0).to_bits());
        h = mix_edge_u64(h, mat.k_stack.to_bits());
        h = mix_edge_u64(h, mat.pm.is_some() as u64);
    }
    h = mix_edge_u64(h, cfg.dirichlet_a.len() as u64);
    for bc in cfg.dirichlet_a {
        h = mix_edge_u64(h, bc.edge as u64);
        h = mix_edge_u64(h, bc.value.re.to_bits());
        h = mix_edge_u64(h, bc.value.im.to_bits());
    }
    h = mix_edge_u64(h, cfg.dirichlet_v.len() as u64);
    for bc in cfg.dirichlet_v {
        h = mix_edge_u64(h, bc.node as u64);
        h = mix_edge_u64(h, bc.value.re.to_bits());
        h = mix_edge_u64(h, bc.value.im.to_bits());
    }
    h
}

impl EdgeHarmonicPrepared {
    fn build(
        mesh: &Mesh,
        edge_mesh: &EdgeMesh,
        materials: &[MagMaterial],
        cfg: &EdgeHarmonicConfig<'_>,
        key: u64,
    ) -> Result<Self, String> {
        let caches = build_elem_caches(mesh, edge_mesh, materials, cfg.regions, cfg.pm_dir_fn)?;
        let n_nodes = mesh.nodes.len();
        let n_edges = edge_mesh.n_edges();
        let n_elems = caches.len();

        let (_is_cond_node, is_v_fixed_cond, v_fixed_val, v_free_map, n_v_free) =
            prepare_conductor_voltage_map(n_nodes, &caches, cfg.dirichlet_v, cfg.ground_unpinned_conductors)?;

        let mut is_dir_a = vec![false; n_edges];
        let mut a_dir = vec![Complex64::new(0.0, 0.0); n_edges];
        for bc in cfg.dirichlet_a {
            if bc.edge >= n_edges {
                return Err(format!("Dirichlet edge {} out of bounds", bc.edge));
            }
            is_dir_a[bc.edge] = true;
            a_dir[bc.edge] = bc.value;
        }

        let eps_reg = match cfg.gauge {
            EdgeGauge::TreeCotree => 0.0,
            EdgeGauge::Regularized { eps_rel } | EdgeGauge::TreeCotreePlusReg { eps_rel } => eps_rel.max(0.0),
        };
        let (a_free_map, n_a_free) = match cfg.gauge {
            EdgeGauge::TreeCotree | EdgeGauge::TreeCotreePlusReg { .. } => {
                let st = build_spanning_tree_av(edge_mesh, &is_dir_a, &is_v_fixed_cond);
                (st.cotree_dof, st.n_cotree_dofs)
            }
            EdgeGauge::Regularized { .. } => {
                let mut m = vec![None; n_edges];
                let mut k = 0usize;
                for ei in 0..n_edges {
                    if !is_dir_a[ei] {
                        m[ei] = Some(k);
                        k += 1;
                    }
                }
                (m, k)
            }
        };

        let n_tot = n_a_free + n_v_free;
        let l_dom = mesh_domain_diag(mesh);
        let l_dom2 = l_dom * l_dom;
        let mut trips = Vec::with_capacity(n_elems * 80);
        let mut rhs_dir_0 = vec![Complex64::new(0.0, 0.0); n_tot];
        let mut rhs_dir_1 = vec![Complex64::new(0.0, 0.0); n_tot];

        // Matrix is affine in omega: A(omega) = K_real + j * omega * M_imag.
        // Assembling K_real + j * M_imag (at omega = 1) builds the exact combined CSC pattern
        // and both affine coefficient vectors in a single pass.
        for ec in &caches {
            let mat = &materials[ec.mat_idx];
            let (nu_lin, _, _) = eval_mat_nu(mat, 0.0);
            let reg_coef = elem_reg_coef(ec, eps_reg, l_dom2);
            let sig = ec.sigma;
            for m in 0..6 {
                let em = ec.edges[m];
                let am_opt = a_free_map[em];
                for n in 0..6 {
                    let en = ec.edges[n];
                    let k_re = nu_lin * ec.vol * dot3(ec.curls[m], ec.curls[n]) + reg_coef * ec.mass[m][n];
                    let m_im = sig * ec.mass[m][n];
                    if let Some(am) = am_opt {
                        if let Some(an) = a_free_map[en] {
                            trips.push(Triplet::new(am, an, Complex64::new(k_re, m_im)));
                        } else if is_dir_a[en] {
                            rhs_dir_0[am] -= a_dir[en] * k_re;
                            rhs_dir_1[am] -= Complex64::new(0.0, m_im) * a_dir[en];
                        }
                    }
                }
                if sig > 0.0 {
                    for k in 0..4 {
                        let nk = ec.nodes[k];
                        let cav_im = sig * ec.c_av[m][k];
                        if let Some(am) = am_opt {
                            if let Some(vk) = v_free_map[nk] {
                                let c = Complex64::new(0.0, cav_im);
                                trips.push(Triplet::new(am, n_a_free + vk, c));
                                trips.push(Triplet::new(n_a_free + vk, am, c));
                            } else if is_v_fixed_cond[nk] {
                                // (j*omega*sig*c_av) * (v_fixed / (j*omega)) = sig*c_av * v_fixed
                                rhs_dir_0[am] -= v_fixed_val[nk] * cav_im;
                            }
                        } else if is_dir_a[em]
                            && let Some(vk) = v_free_map[nk]
                        {
                            rhs_dir_1[n_a_free + vk] -= Complex64::new(0.0, cav_im) * a_dir[em];
                        }
                    }
                }
            }
            if sig > 0.0 {
                for k in 0..4 {
                    let nk = ec.nodes[k];
                    if let Some(vk) = v_free_map[nk] {
                        for l in 0..4 {
                            let nl = ec.nodes[l];
                            let kvv_im = sig * ec.k_vv[k][l];
                            if let Some(vl) = v_free_map[nl] {
                                trips.push(Triplet::new(n_a_free + vk, n_a_free + vl, Complex64::new(0.0, kvv_im)));
                            } else if is_v_fixed_cond[nl] {
                                // (j*omega*sig*k_vv) * (v_fixed / (j*omega)) = sig*k_vv * v_fixed
                                rhs_dir_0[n_a_free + vk] -= v_fixed_val[nl] * kvv_im;
                            }
                        }
                    }
                }
            }
        }

        let (sym_csc, k_real, m_imag, sym_lu) = if n_tot > 0 {
            let mat_unit = SparseColMat::<usize, Complex64>::try_new_from_triplets(n_tot, n_tot, &trips)
                .map_err(|e| format!("harmonic sparse assembly failed: {e:?}"))?;
            let (sym_csc, unit_vals) = mat_unit.into_parts();
            let sym_lu = faer::sparse::linalg::lu::factorize_symbolic_lu(sym_csc.as_ref(), Default::default())
                .map_err(|e| format!("harmonic symbolic LU failed: {e:?}"))?;
            let k_real: Vec<f64> = unit_vals.iter().map(|c| c.re).collect();
            let m_imag: Vec<f64> = unit_vals.iter().map(|c| c.im).collect();
            (Some(sym_csc), k_real, m_imag, Some(Arc::new(sym_lu)))
        } else {
            (None, Vec::new(), Vec::new(), None)
        };

        Ok(Self {
            key,
            n_nodes,
            n_edges,
            n_tot,
            n_a_free,
            caches,
            v_fixed_val,
            v_free_map,
            a_dir,
            a_free_map,
            rhs_dir_0,
            rhs_dir_1,
            sym_csc,
            k_real,
            m_imag,
            sym_lu,
        })
    }
}

fn build_harmonic_f_edge(
    mesh: &Mesh,
    caches: &[EdgeElemCache],
    n_edges: usize,
    cfg: &EdgeHarmonicConfig<'_>,
) -> Result<Vec<Complex64>, String> {
    let n_elems = caches.len();
    let mut f_edge = vec![Complex64::new(0.0, 0.0); n_edges];
    if let Some(js_c) = cfg.elem_js {
        if js_c.len() != n_elems {
            return Err("elem_js length mismatch".into());
        }
        for (ei, ec) in caches.iter().enumerate() {
            let js = js_c[ei];
            for (m, &[ia, ib]) in TET_EDGES.iter().enumerate() {
                let gdiff = sub3(ec.grad[ib], ec.grad[ia]);
                let d = js[0] * gdiff[0] + js[1] * gdiff[1] + js[2] * gdiff[2];
                f_edge[ec.edges[m]] += d * (ec.signs[m] * ec.vol / 4.0);
            }
        }
    } else if let Some(js_r) = cfg.elem_js_real {
        if js_r.len() != n_elems {
            return Err("elem_js_real length mismatch".into());
        }
        for (ei, ec) in caches.iter().enumerate() {
            let js = js_r[ei];
            for (m, &[ia, ib]) in TET_EDGES.iter().enumerate() {
                let val = ec.signs[m] * (ec.vol / 4.0) * dot3(js, sub3(ec.grad[ib], ec.grad[ia]));
                f_edge[ec.edges[m]] += Complex64::new(val, 0.0);
            }
        }
    }
    for nf in cfg.neumann_h {
        if nf.elem >= n_elems {
            return Err(format!("Neumann element {} out of range", nf.elem));
        }
        let ec = &caches[nf.elem];
        let (n_area, _, lam_c) = neumann_face_geom(mesh, ec, nf.face)?;
        let n_unit = unit_or_zero3(n_area);
        let area = norm3(n_area);
        let hxn = [
            nf.h_ext[1] * n_unit[2] - nf.h_ext[2] * n_unit[1],
            nf.h_ext[2] * n_unit[0] - nf.h_ext[0] * n_unit[2],
            nf.h_ext[0] * n_unit[1] - nf.h_ext[1] * n_unit[0],
        ];
        for (m, &[ia, ib]) in TET_EDGES.iter().enumerate() {
            let wm = scale3(sub3(scale3(ec.grad[ib], lam_c[ia]), scale3(ec.grad[ia], lam_c[ib])), ec.signs[m]);
            let dot_val = hxn[0] * wm[0] + hxn[1] * wm[1] + hxn[2] * wm[2];
            f_edge[ec.edges[m]] += dot_val * area;
        }
    }
    Ok(f_edge)
}

#[allow(clippy::too_many_arguments)]
fn solve_edge_harmonic_with_prep(
    prep: &EdgeHarmonicPrepared,
    materials: &[MagMaterial],
    f_edge: &[Complex64],
    freq_hz: f64,
    par: faer::Par,
    numeric: &mut faer::sparse::linalg::lu::NumericLu<usize, Complex64>,
    fac_buf: &mut faer::dyn_stack::MemBuffer,
    sol_buf: &mut faer::dyn_stack::MemBuffer,
    vals: &mut [Complex64],
    rhs: &mut [Complex64],
) -> Result<EdgeHarmonicResult, String> {
    if !(freq_hz > 0.0) {
        return Err(format!(
            "solve_edge_harmonic requires positive frequency (got {} Hz); use solve_edge_static for DC",
            freq_hz
        ));
    }
    let omega = 2.0 * std::f64::consts::PI * freq_hz;
    let jw = Complex64::new(0.0, omega);
    let n_tot = prep.n_tot;
    let n_a_free = prep.n_a_free;

    let mut a_edge = prep.a_dir.clone();
    let mut v_node = prep.v_fixed_val.clone();
    if n_tot > 0 {
        for i in 0..n_tot {
            rhs[i] = prep.rhs_dir_0[i] + prep.rhs_dir_1[i] * omega;
        }
        for (ei, fm) in prep.a_free_map.iter().enumerate() {
            if let Some(da) = *fm {
                rhs[da] += f_edge[ei];
            }
        }
        for ((v, &kr), &mi) in vals.iter_mut().zip(prep.k_real.iter()).zip(prep.m_imag.iter()) {
            *v = Complex64::new(kr, omega * mi);
        }
        let sym_csc = prep.sym_csc.as_ref().unwrap();
        let sym_lu = prep.sym_lu.as_ref().unwrap();
        let mat_ref = SparseColMatRef::new(sym_csc.as_ref(), vals);
        sym_lu
            .factorize_numeric_lu::<Complex64>(
                numeric,
                mat_ref,
                par,
                faer::dyn_stack::MemStack::new(fac_buf),
                Default::default(),
            )
            .map_err(|e| format!("harmonic LU failed: {e:?}"))?;
        faer::sparse::linalg::lu::LuRef::new_unchecked(sym_lu, numeric).solve_in_place_with_conj(
            faer::Conj::No,
            MatMut::from_column_major_slice_mut(rhs, n_tot, 1),
            par,
            faer::dyn_stack::MemStack::new(sol_buf),
        );
        for (ei, fm) in prep.a_free_map.iter().enumerate() {
            if let Some(da) = *fm {
                a_edge[ei] = rhs[da];
            }
        }
        for (ni, fm) in prep.v_free_map.iter().enumerate() {
            if let Some(dv) = *fm {
                v_node[ni] = jw * rhs[n_a_free + dv];
            }
        }
    }

    // Recover B, H, J_e, eddy loss, and time-averaged stored energy.
    let n_elems = prep.caches.len();
    let mut elem_b = Vec::with_capacity(n_elems);
    let mut elem_h = Vec::with_capacity(n_elems);
    let mut elem_je = Vec::with_capacity(n_elems);
    let mut elem_loss_density = Vec::with_capacity(n_elems);
    let mut total_eddy_loss = 0.0;
    let mut stored_energy_avg = 0.0;
    let mut max_b = 0.0f64;

    for ec in &prep.caches {
        let (nu_lin, _, _) = eval_mat_nu(&materials[ec.mat_idx], 0.0);
        let mut b = [Complex64::new(0.0, 0.0); 3];
        let mut a_cen = [Complex64::new(0.0, 0.0); 3];
        for m in 0..6 {
            let am = a_edge[ec.edges[m]];
            let [ia, ib] = TET_EDGES[m];
            let wm_cen = scale3(sub3(ec.grad[ib], ec.grad[ia]), 0.25 * ec.signs[m]);
            for d in 0..3 {
                b[d] += am * ec.curls[m][d];
                a_cen[d] += am * wm_cen[d];
            }
        }
        let b_norm2: f64 = b.iter().map(|c| c.norm_sqr()).sum();
        max_b = max_b.max(b_norm2.sqrt());
        stored_energy_avg += 0.25 * ec.vol * nu_lin * b_norm2;

        let h = [b[0] * nu_lin, b[1] * nu_lin, b[2] * nu_lin];
        let mut je = [Complex64::new(0.0, 0.0); 3];
        let mut p_e = 0.0;
        if ec.sigma > 0.0 {
            let mut grad_v = [Complex64::new(0.0, 0.0); 3];
            for k in 0..4 {
                let vk = v_node[ec.nodes[k]];
                for d in 0..3 {
                    grad_v[d] += vk * ec.grad[k][d];
                }
            }
            for d in 0..3 {
                je[d] = -(jw * a_cen[d] + grad_v[d]) * ec.sigma;
            }
            // Exact element Joule power: 0.5 * sigma * int |j*w*A + grad V|^2 dOmega.
            let ea: [Complex64; 6] = std::array::from_fn(|m| jw * a_edge[ec.edges[m]]);
            let ve: [Complex64; 4] = std::array::from_fn(|k| v_node[ec.nodes[k]]);
            let mut term_aa = 0.0;
            let mut term_av = 0.0;
            let mut term_vv = 0.0;
            for m in 0..6 {
                for n in 0..6 {
                    term_aa += (ea[m].conj() * ec.mass[m][n] * ea[n]).re;
                }
                for k in 0..4 {
                    term_av += (ea[m].conj() * ec.c_av[m][k] * ve[k]).re;
                }
            }
            for k in 0..4 {
                for l in 0..4 {
                    term_vv += (ve[k].conj() * ec.k_vv[k][l] * ve[l]).re;
                }
            }
            p_e = 0.5 * ec.sigma * (term_aa + 2.0 * term_av + term_vv);
        }
        total_eddy_loss += p_e;
        elem_loss_density.push(p_e / ec.vol);
        elem_b.push(b);
        elem_h.push(h);
        elem_je.push(je);
    }

    Ok(EdgeHarmonicResult {
        a_edge,
        v_node,
        elem_b,
        elem_h,
        elem_je,
        elem_loss_density,
        total_eddy_loss,
        stored_energy_avg,
        max_b,
        n_dofs: n_tot,
    })
}

/// Solve linear time-harmonic 3D MQS ($\mathbf{A}$–$V$) system reusing cached element operators,
/// gauge tree, invariant CSC pattern, affine `(K_real, M_imag)` arrays, and [`SymbolicLu`] across
/// repeated frequency-sweep calls on fixed mesh topology.
pub fn solve_edge_harmonic_cached(
    mesh: &Mesh,
    edge_mesh: &EdgeMesh,
    materials: &[MagMaterial],
    cfg: &EdgeHarmonicConfig<'_>,
    harmonic_cache: &mut EdgeHarmonicCache,
) -> Result<EdgeHarmonicResult, String> {
    if !(cfg.freq_hz > 0.0) {
        return Err(format!(
            "solve_edge_harmonic requires positive frequency (got {} Hz); use solve_edge_static for DC",
            cfg.freq_hz
        ));
    }
    let key = compute_harmonic_prep_key(mesh, edge_mesh, materials, cfg);
    let n_nodes = mesh.nodes.len();
    let n_edges = edge_mesh.n_edges();
    let reuse = cfg.pm_dir_fn.is_none()
        && harmonic_cache
            .prep
            .as_ref()
            .is_some_and(|p| p.key == key && p.n_nodes == n_nodes && p.n_edges == n_edges);
    if !reuse {
        harmonic_cache.prep = Some(EdgeHarmonicPrepared::build(mesh, edge_mesh, materials, cfg, key)?);
    }
    let prep = harmonic_cache.prep.as_ref().unwrap();
    let f_edge = build_harmonic_f_edge(mesh, &prep.caches, n_edges, cfg)?;

    let par = if prep.n_tot > 0 {
        crate::exec::faer_par_for(prep.n_tot, prep.k_real.len())
    } else {
        faer::Par::Seq
    };
    let mut numeric = faer::sparse::linalg::lu::NumericLu::new();
    let (mut fac_buf, mut sol_buf) = if let Some(sym_lu) = prep.sym_lu.as_ref() {
        let fac_req = sym_lu.factorize_numeric_lu_scratch::<Complex64>(par, Default::default());
        let sol_req = sym_lu.solve_in_place_scratch::<Complex64>(1, par);
        (
            faer::dyn_stack::MemBuffer::try_new(fac_req)
                .map_err(|_| "harmonic LU scratch allocation failed".to_string())?,
            faer::dyn_stack::MemBuffer::try_new(sol_req)
                .map_err(|_| "harmonic solve scratch allocation failed".to_string())?,
        )
    } else {
        (
            faer::dyn_stack::MemBuffer::new(faer::dyn_stack::StackReq::EMPTY),
            faer::dyn_stack::MemBuffer::new(faer::dyn_stack::StackReq::EMPTY),
        )
    };
    let mut vals = vec![Complex64::new(0.0, 0.0); prep.k_real.len()];
    let mut rhs = vec![Complex64::new(0.0, 0.0); prep.n_tot];
    solve_edge_harmonic_with_prep(
        prep,
        materials,
        &f_edge,
        cfg.freq_hz,
        par,
        &mut numeric,
        &mut fac_buf,
        &mut sol_buf,
        &mut vals,
        &mut rhs,
    )
}

/// Solve a time-harmonic 3D MQS frequency sweep over `freqs_hz` with constant source excitation,
/// building element operators, spanning-tree gauge, CSC pattern, affine `(K_real, M_imag)` arrays,
/// and symbolic LU ordering once, then sweeping frequencies across bounded Rayon workers using
/// `Par::Seq` inside each worker (deterministic frequency order).
pub fn solve_edge_harmonic_sweep(
    mesh: &Mesh,
    edge_mesh: &EdgeMesh,
    materials: &[MagMaterial],
    base_cfg: &EdgeHarmonicConfig<'_>,
    freqs_hz: &[f64],
) -> Result<Vec<EdgeHarmonicResult>, String> {
    if freqs_hz.is_empty() {
        return Ok(Vec::new());
    }
    let key = compute_harmonic_prep_key(mesh, edge_mesh, materials, base_cfg);
    let prep = EdgeHarmonicPrepared::build(mesh, edge_mesh, materials, base_cfg, key)?;
    let f_edge = build_harmonic_f_edge(mesh, &prep.caches, edge_mesh.n_edges(), base_cfg)?;

    let make_worker_bufs = || -> Result<
        (
            faer::sparse::linalg::lu::NumericLu<usize, Complex64>,
            faer::dyn_stack::MemBuffer,
            faer::dyn_stack::MemBuffer,
            Vec<Complex64>,
            Vec<Complex64>,
        ),
        String,
    > {
        let (fac_buf, sol_buf) = if let Some(sym_lu) = prep.sym_lu.as_ref() {
            let fac_req = sym_lu.factorize_numeric_lu_scratch::<Complex64>(faer::Par::Seq, Default::default());
            let sol_req = sym_lu.solve_in_place_scratch::<Complex64>(1, faer::Par::Seq);
            (
                faer::dyn_stack::MemBuffer::try_new(fac_req)
                    .map_err(|_| "harmonic sweep LU scratch allocation failed".to_string())?,
                faer::dyn_stack::MemBuffer::try_new(sol_req)
                    .map_err(|_| "harmonic sweep solve scratch allocation failed".to_string())?,
            )
        } else {
            (
                faer::dyn_stack::MemBuffer::new(faer::dyn_stack::StackReq::EMPTY),
                faer::dyn_stack::MemBuffer::new(faer::dyn_stack::StackReq::EMPTY),
            )
        };
        Ok((
            faer::sparse::linalg::lu::NumericLu::new(),
            fac_buf,
            sol_buf,
            vec![Complex64::new(0.0, 0.0); prep.k_real.len()],
            vec![Complex64::new(0.0, 0.0); prep.n_tot],
        ))
    };

    let nnz = prep.k_real.len();
    let est_worker_bytes = (nnz.saturating_mul(256) + prep.n_tot.saturating_mul(256)).max(64 * 1024);
    let n_workers = sweep_worker_count(freqs_hz.len(), est_worker_bytes);
    if n_workers <= 1 {
        let (mut numeric, mut fac_buf, mut sol_buf, mut vals, mut rhs) = make_worker_bufs()?;
        let mut out = Vec::with_capacity(freqs_hz.len());
        for &f in freqs_hz {
            out.push(solve_edge_harmonic_with_prep(
                &prep,
                materials,
                &f_edge,
                f,
                faer::Par::Seq,
                &mut numeric,
                &mut fac_buf,
                &mut sol_buf,
                &mut vals,
                &mut rhs,
            )?);
        }
        return Ok(out);
    }

    crate::exec::run_with_threads(n_workers, || {
        freqs_hz
            .par_iter()
            .map_init(make_worker_bufs, |bufs_res, &f| {
                let (numeric, fac_buf, sol_buf, vals, rhs) = bufs_res.as_mut().map_err(|e| e.clone())?;
                crate::exec::with_thread_budget(Some(1), || {
                    solve_edge_harmonic_with_prep(
                        &prep,
                        materials,
                        &f_edge,
                        f,
                        faer::Par::Seq,
                        numeric,
                        fac_buf,
                        sol_buf,
                        vals,
                        rhs,
                    )
                })
            })
            .collect()
    })
}

// ==============================================================================
// 3. Transient MQS (Backward Euler A-V)
// ==============================================================================

/// Per-step configuration for `EdgeTransientSolver::step`.
pub struct EdgeTransientStepConfig<'a> {
    pub dt: f64,
    pub regions: &'a [EdgeRegionSpec],
    pub gauge: EdgeGauge,
    pub dirichlet_a: &'a [EdgeDirichletBc],
    pub dirichlet_v: &'a [VoltageDirichletBc],
    pub neumann_h: &'a [EdgeNeumannFace],
    pub elem_js: Option<&'a [[f64; 3]]>,
    /// Optional precomputed edge load vector $\mathbf{f}_J$ (length `n_edges`), skipping element
    /// integration of `elem_js` when provided.
    pub precomputed_f_j: Option<&'a [f64]>,
    pub js_fn: Option<&'a dyn Fn(u32, [f64; 3]) -> [f64; 3]>,
    pub pm_dir_fn: Option<&'a dyn Fn(u32, [f64; 3]) -> [f64; 3]>,
    pub ground_unpinned_conductors: bool,
    pub max_newton_iters: usize,
    pub rel_tol: f64,
    pub abs_tol: f64,
    /// Enable CG + AMS (`crate::pde::ams::solve_edge_system_cg`) on SPD Regularized-gauge systems
    /// with no free voltage DOFs (also auto-selected for nonlinear systems above 15,000 DOFs).
    pub ams_cg: bool,
}

impl<'a> EdgeTransientStepConfig<'a> {
    pub fn new(dt: f64, regions: &'a [EdgeRegionSpec]) -> Self {
        Self {
            dt,
            regions,
            gauge: EdgeGauge::TreeCotree,
            dirichlet_a: &[],
            dirichlet_v: &[],
            neumann_h: &[],
            elem_js: None,
            precomputed_f_j: None,
            js_fn: None,
            pm_dir_fn: None,
            ground_unpinned_conductors: true,
            max_newton_iters: 25,
            rel_tol: 1e-10,
            abs_tol: 1e-12,
            ams_cg: false,
        }
    }
}

/// Free-DOF threshold above which nonlinear SPD `Regularized`-gauge transient 3D edge solves
/// automatically use CG + AMS (`crate::pde::ams::solve_edge_system_cg`) with direct fallback.
const TRANSIENT_AMS_MIN_DOFS: usize = 15_000;

#[inline]
fn mix_edge_u64(h: u64, v: u64) -> u64 {
    (h ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(27)
}

/// Persistent element operators, conductor topology, tree-cotree gauge, and linear fast-path
/// index lists retained across transient time steps of [`EdgeTransientSolver`].
struct EdgeTransientPrepared {
    key: u64,
    n_nodes: usize,
    n_edges: usize,
    caches: Vec<EdgeElemCache>,
    is_linear: bool,
    elem_nu_lin: Vec<f64>,
    is_cond_node: Vec<bool>,
    is_v_fixed_cond: Vec<bool>,
    v_free_map: Vec<Option<usize>>,
    n_v_free: usize,
    is_dir_a: Vec<bool>,
    is_tree_edge: Vec<bool>,
    a_free_map: Vec<Option<usize>>,
    n_a_free: usize,
    /// Precomputed static PM load vector on free edge DOFs (`0..n_a_free`).
    f_pm_free: Vec<f64>,
    /// Indices of conducting elements (`sigma > 0`).
    cond_elems: Vec<usize>,
    /// Indices of elements touching at least one Dirichlet edge.
    dir_edge_elems: Vec<usize>,
    /// Indices of conducting elements touching at least one fixed-voltage node.
    dir_v_elems: Vec<usize>,
}

/// Output snapshot after one Backward Euler MQS time step.
#[derive(Clone, Debug)]
pub struct EdgeTransientState {
    pub time: f64,
    pub a_edge: Vec<f64>,
    pub v_node: Vec<f64>,
    pub elem_b: Vec<[f64; 3]>,
    pub elem_h: Vec<[f64; 3]>,
    pub elem_je: Vec<[f64; 3]>,
    pub elem_loss_density: Vec<f64>,
    pub total_eddy_loss: f64,
    pub energy: f64,
    pub max_b: f64,
    pub newton_iters: usize,
}

/// Cached linear constant-dt Schur complement data for voltage-forced stranded coils.
struct EdgeLinSchurCache {
    key: u64,
    n_tot: usize,
    /// Indices into `coils` that are voltage-driven.
    volt_indices: Vec<usize>,
    /// Unit-field responses `z_v = A_mat^{-1} c_{free,v}` (length `n_tot`) for each voltage-driven coil.
    z_cols: Vec<Vec<f64>>,
    /// Dense row-major `n_v x n_v` SPD Schur complement matrix `S`.
    schur_mat: Vec<f64>,
}

/// Stranded coil specification for coupled 3D voltage- or mixed-mode transient stepping.
///
/// The coil enters the weak form via its discretely solenoidal unit-current coupling vector
/// $\mathbf{c}_w$ with entries $c_{w,e} = \int_{\Omega_w} \mathbf{j}_w \cdot \mathbf{w}_e\, d\Omega$,
/// giving flux linkage $\Phi_w = \mathbf{c}_w^T \mathbf{a}$ [Wb] and coil source load
/// $\mathbf{c}_w I_w$ [A], coupled to the circuit equation
/// $$R_w I_w^{n+1} + L_{\text{end},w}\frac{I_w^{n+1} - I_w^n}{\Delta t}
///   + \frac{\mathbf{c}_w^T (\mathbf{a}^{n+1} - \mathbf{a}^n)}{\Delta t} = V_w(t^{n+1}).$$
pub struct EdgeCoilSpec<'a> {
    /// Total winding DC/series resistance $R_w$ [Ω] ($\ge 0$).
    pub resistance: f64,
    /// Optional series end-turn leakage inductance $L_{\text{end},w}$ [H] ($\ge 0$).
    pub l_end: f64,
    /// Unit-current element current density $\mathbf{j}_w$ [A/m² per A of terminal current]
    /// (turns and polarity included). Ignored if `coupling_vec` is `Some`.
    pub unit_js: Option<&'a [[f64; 3]]>,
    /// Precomputed edge Galerkin coupling vector $\mathbf{c}_w$ (length `n_edges`).
    pub coupling_vec: Option<&'a [f64]>,
}

/// Excitation mode for one stranded coil during a coupled 3D transient step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EdgeCoilExcitation {
    /// Prescribed terminal current $I_w^{n+1}$ [A].
    Current(f64),
    /// Prescribed terminal voltage $V_w^{n+1}$ [V].
    Voltage(f64),
}

/// Output snapshot after one coupled 3D edge-FEM + stranded-coil Backward Euler step.
#[derive(Clone, Debug)]
pub struct EdgeTransientStep {
    pub state: EdgeTransientState,
    /// Solved terminal currents $I_w^{n+1}$ [A].
    pub currents: Vec<f64>,
    /// Terminal voltages $V_w^{n+1}$ [V] (imposed for voltage-driven coils, recovered for current-driven).
    pub voltages: Vec<f64>,
    /// Total coil flux linkages $\Phi_w^{n+1} = \mathbf{c}_w^T \mathbf{a}^{n+1}$ [Wb].
    pub flux_linkages: Vec<f64>,
    /// Winding copper Joule losses $P_{\text{cu},w} = R_w (I_w^{n+1})^2$ [W].
    pub copper_losses: Vec<f64>,
    /// Total eddy-current loss in conducting regions [W] (mirrors `state.total_eddy_loss`).
    pub eddy_loss_w: f64,
    /// Maximum absolute voltage circuit equation residual across all coils [V].
    pub max_voltage_residual: f64,
}

/// Stateful Backward Euler transient 3D MQS solver with persistent element caches, spanning-tree
/// gauge, symbolic/numeric Cholesky/LU caching, linear constant-dt fast path, and exact
/// Schur-complement coupling for voltage-forced stranded coils.
pub struct EdgeTransientSolver {
    pub time: f64,
    pub a_prev: Vec<f64>,
    pub v_prev: Vec<f64>,
    pub i_prev: Vec<f64>,
    sparse_cache: EdgeRealSparseCache,
    prepared: Option<EdgeTransientPrepared>,
    lin_schur: Option<EdgeLinSchurCache>,
}

impl EdgeTransientSolver {
    pub fn new(n_edges: usize, n_nodes: usize) -> Self {
        Self {
            time: 0.0,
            a_prev: vec![0.0; n_edges],
            v_prev: vec![0.0; n_nodes],
            i_prev: Vec::new(),
            sparse_cache: EdgeRealSparseCache::default(),
            prepared: None,
            lin_schur: None,
        }
    }

    pub fn from_initial(time: f64, a_init: Vec<f64>, v_init: Vec<f64>) -> Self {
        Self {
            time,
            a_prev: a_init,
            v_prev: v_init,
            i_prev: Vec::new(),
            sparse_cache: EdgeRealSparseCache::default(),
            prepared: None,
            lin_schur: None,
        }
    }

    /// Sets the previous-step coil terminal currents [A] (for warm starting from a DC equilibrium).
    pub fn set_initial_currents(&mut self, currents: Vec<f64>) {
        self.i_prev = currents;
    }

    /// Returns the stored previous-step coil terminal currents [A].
    pub fn i_prev(&self) -> &[f64] {
        &self.i_prev
    }

    /// Invalidates cached element operators, spanning-tree gauge, sparse factorizations, and Schur data.
    pub fn invalidate(&mut self) {
        self.prepared = None;
        self.sparse_cache.invalidate();
        self.lin_schur = None;
    }

    fn compute_prep_key(
        mesh: &Mesh,
        edge_mesh: &EdgeMesh,
        materials: &[MagMaterial],
        cfg: &EdgeTransientStepConfig<'_>,
    ) -> u64 {
        let mut h = mix_edge_u64(mesh.nodes.len() as u64, mesh.elems.len() as u64);
        h = mix_edge_u64(h, edge_mesh.n_edges() as u64);
        h = mix_edge_u64(h, mesh.nodes.as_ptr() as usize as u64);
        h = mix_edge_u64(h, edge_mesh.edges.as_ptr() as usize as u64);
        h = mix_edge_u64(h, cfg.ground_unpinned_conductors as u64);
        let (gtag, eps) = match cfg.gauge {
            EdgeGauge::TreeCotree => (0u64, 0.0f64),
            EdgeGauge::Regularized { eps_rel } => (1u64, eps_rel.max(0.0)),
            EdgeGauge::TreeCotreePlusReg { eps_rel } => (2u64, eps_rel.max(0.0)),
        };
        h = mix_edge_u64(h, gtag);
        h = mix_edge_u64(h, eps.to_bits());
        h = mix_edge_u64(h, cfg.regions.len() as u64);
        for spec in cfg.regions {
            h = mix_edge_u64(h, spec.material_idx as u64);
            h = mix_edge_u64(h, spec.temp_c.to_bits());
            for v in spec.pm_dir {
                h = mix_edge_u64(h, v.to_bits());
            }
        }
        h = mix_edge_u64(h, materials.len() as u64);
        for mat in materials {
            h = mix_edge_u64(h, mat.bh.is_linear() as u64);
            h = mix_edge_u64(h, mat.bh.eval_nu_dnu(0.0).0.to_bits());
            h = mix_edge_u64(h, mat.sigma_at(20.0).to_bits());
            h = mix_edge_u64(h, mat.k_stack.to_bits());
            h = mix_edge_u64(h, mat.pm.is_some() as u64);
        }
        h = mix_edge_u64(h, cfg.dirichlet_a.len() as u64);
        for bc in cfg.dirichlet_a {
            h = mix_edge_u64(h, bc.edge as u64);
        }
        h = mix_edge_u64(h, cfg.dirichlet_v.len() as u64);
        for bc in cfg.dirichlet_v {
            h = mix_edge_u64(h, bc.node as u64);
        }
        h
    }

    /// Precomputes persistent element caches, conductor union-find grounding, and spanning-tree
    /// gauge so repeated [`Self::step`] calls reuse them without per-step reconstruction.
    pub fn prepare(
        &mut self,
        mesh: &Mesh,
        edge_mesh: &EdgeMesh,
        materials: &[MagMaterial],
        cfg: &EdgeTransientStepConfig<'_>,
    ) -> Result<(), String> {
        let key = Self::compute_prep_key(mesh, edge_mesh, materials, cfg);
        let n_nodes = mesh.nodes.len();
        let n_edges = edge_mesh.n_edges();
        if cfg.pm_dir_fn.is_none()
            && self.prepared.as_ref().is_some_and(|p| p.key == key && p.n_nodes == n_nodes && p.n_edges == n_edges)
        {
            return Ok(());
        }

        let caches = build_elem_caches(mesh, edge_mesh, materials, cfg.regions, cfg.pm_dir_fn)?;
        let is_linear = caches.iter().all(|ec| materials[ec.mat_idx].bh.is_linear());
        let elem_nu_lin: Vec<f64> = if is_linear {
            caches.iter().map(|ec| eval_mat_nu(&materials[ec.mat_idx], 0.0).0).collect()
        } else {
            Vec::new()
        };

        // Determine conducting nodes & fixed V nodes.
        let mut is_cond_node = vec![false; n_nodes];
        let mut cond_elems = Vec::new();
        for (ei, ec) in caches.iter().enumerate() {
            if ec.sigma > 0.0 {
                cond_elems.push(ei);
                for &ni in &ec.nodes {
                    is_cond_node[ni] = true;
                }
            }
        }
        let mut is_v_fixed_cond = vec![false; n_nodes];
        for bc in cfg.dirichlet_v {
            let i = bc.node as usize;
            if i >= n_nodes {
                return Err(format!("Voltage Dirichlet node {i} out of bounds"));
            }
            if is_cond_node[i] {
                is_v_fixed_cond[i] = true;
            }
        }
        if cfg.ground_unpinned_conductors {
            let mut parent = crate::dsu::Dsu::new(n_nodes);
            for &ei in &cond_elems {
                let ec = &caches[ei];
                for &ni in &ec.nodes[1..] {
                    parent.union(ni, ec.nodes[0]);
                }
            }
            let mut has_pin: BTreeMap<usize, bool> = BTreeMap::new();
            let mut rep: BTreeMap<usize, usize> = BTreeMap::new();
            for i in 0..n_nodes {
                if !is_cond_node[i] {
                    continue;
                }
                let r = parent.find(i);
                rep.entry(r).or_insert(i);
                let e = has_pin.entry(r).or_insert(false);
                if is_v_fixed_cond[i] {
                    *e = true;
                }
            }
            for (r, pinned) in has_pin {
                if !pinned {
                    let pnode = rep[&r];
                    is_v_fixed_cond[pnode] = true;
                }
            }
        }
        let mut v_free_map = vec![None; n_nodes];
        let mut n_v_free = 0usize;
        for i in 0..n_nodes {
            if is_cond_node[i] && !is_v_fixed_cond[i] {
                v_free_map[i] = Some(n_v_free);
                n_v_free += 1;
            }
        }

        let mut is_dir_a = vec![false; n_edges];
        for bc in cfg.dirichlet_a {
            if bc.edge >= n_edges {
                return Err(format!("Dirichlet edge {} out of bounds", bc.edge));
            }
            is_dir_a[bc.edge] = true;
        }
        let (a_free_map, n_a_free, is_tree_edge) = match cfg.gauge {
            EdgeGauge::TreeCotree | EdgeGauge::TreeCotreePlusReg { .. } => {
                let st = build_spanning_tree_av(edge_mesh, &is_dir_a, &is_v_fixed_cond);
                (st.cotree_dof, st.n_cotree_dofs, st.is_tree_edge)
            }
            EdgeGauge::Regularized { .. } => {
                let mut m = vec![None; n_edges];
                let mut k = 0usize;
                for ei in 0..n_edges {
                    if !is_dir_a[ei] {
                        m[ei] = Some(k);
                        k += 1;
                    }
                }
                (m, k, vec![false; n_edges])
            }
        };

        let mut f_pm_free = vec![0.0; n_a_free];
        let mut dir_edge_elems = Vec::new();
        let mut dir_v_elems = Vec::new();
        for (ei, ec) in caches.iter().enumerate() {
            if dot3(ec.br_vec, ec.br_vec) > 0.0 {
                for m in 0..6 {
                    if let Some(am) = a_free_map[ec.edges[m]] {
                        f_pm_free[am] += ec.vol * ec.nu_rec * dot3(ec.br_vec, ec.curls[m]);
                    }
                }
            }
            if ec.edges.iter().any(|&e| is_dir_a[e]) {
                dir_edge_elems.push(ei);
            }
            if ec.sigma > 0.0 && ec.nodes.iter().any(|&n| is_v_fixed_cond[n]) {
                dir_v_elems.push(ei);
            }
        }

        self.sparse_cache.invalidate();
        self.lin_schur = None;
        self.prepared = Some(EdgeTransientPrepared {
            key,
            n_nodes,
            n_edges,
            caches,
            is_linear,
            elem_nu_lin,
            is_cond_node,
            is_v_fixed_cond,
            v_free_map,
            n_v_free,
            is_dir_a,
            is_tree_edge,
            a_free_map,
            n_a_free,
            f_pm_free,
            cond_elems,
            dir_edge_elems,
            dir_v_elems,
        });
        Ok(())
    }

    /// Advance one Backward Euler step of duration `cfg.dt` [s].
    pub fn step(
        &mut self,
        mesh: &Mesh,
        edge_mesh: &EdgeMesh,
        materials: &[MagMaterial],
        cfg: &EdgeTransientStepConfig<'_>,
    ) -> Result<EdgeTransientState, String> {
        if !(cfg.dt > 0.0) {
            return Err(format!("transient time step dt must be positive, got {}", cfg.dt));
        }
        let n_nodes = mesh.nodes.len();
        let n_edges = edge_mesh.n_edges();
        if self.a_prev.len() != n_edges || self.v_prev.len() != n_nodes {
            return Err("EdgeTransientSolver state size does not match mesh".into());
        }

        self.prepare(mesh, edge_mesh, materials, cfg)?;
        let Self { time, a_prev, v_prev, sparse_cache, prepared, .. } = self;
        let prep = prepared.as_ref().expect("EdgeTransientPrepared initialized");
        let caches = &prep.caches;
        let n_elems = caches.len();
        let inv_dt = 1.0 / cfg.dt;
        let n_a_free = prep.n_a_free;
        let n_v_free = prep.n_v_free;
        let n_tot = n_a_free + n_v_free;
        let l_dom = mesh_domain_diag(mesh);
        let l_dom2 = l_dom * l_dom;
        let eps_reg = match cfg.gauge {
            EdgeGauge::TreeCotree => 0.0,
            EdgeGauge::Regularized { eps_rel } | EdgeGauge::TreeCotreePlusReg { eps_rel } => eps_rel.max(0.0),
        };

        // Current Dirichlet values (read fresh every step so time-varying BCs are exact).
        let mut a_cur = a_prev.clone();
        for ei in 0..n_edges {
            if prep.is_tree_edge[ei] && !prep.is_dir_a[ei] {
                a_cur[ei] = 0.0;
            }
        }
        let mut any_nonzero_dir_a = false;
        for bc in cfg.dirichlet_a {
            a_cur[bc.edge] = bc.value;
            if bc.value != 0.0 {
                any_nonzero_dir_a = true;
            }
        }

        // Time-integrated scalar potential V_tilde = dt * V [Wb] makes system symmetric SPD!
        let mut vt_cur: Vec<f64> = v_prev.iter().map(|v| v * cfg.dt).collect();
        for i in 0..n_nodes {
            if prep.is_v_fixed_cond[i] || !prep.is_cond_node[i] {
                vt_cur[i] = 0.0;
            }
        }
        let mut any_nonzero_dir_v = false;
        for bc in cfg.dirichlet_v {
            let i = bc.node as usize;
            if prep.is_cond_node[i] {
                vt_cur[i] = bc.value * cfg.dt;
                if bc.value != 0.0 {
                    any_nonzero_dir_v = true;
                }
            }
        }

        let (f_j_owned, f_neu) = if let Some(pf) = cfg.precomputed_f_j {
            if pf.len() != n_edges {
                return Err(format!("precomputed_f_j length {} does not match n_edges {n_edges}", pf.len()));
            }
            let (_, fn_v) = if cfg.neumann_h.is_empty() {
                (Vec::new(), Vec::new())
            } else {
                assemble_static_edge_rhs(mesh, caches, n_edges, None, None, cfg.neumann_h)?
            };
            (None, fn_v)
        } else {
            let (fj, fn_v) = assemble_static_edge_rhs(mesh, caches, n_edges, cfg.elem_js, cfg.js_fn, cfg.neumann_h)?;
            (Some(fj), fn_v)
        };
        let f_j: &[f64] = cfg.precomputed_f_j.unwrap_or_else(|| f_j_owned.as_deref().unwrap());

        let use_ams_lin = n_v_free == 0 && matches!(cfg.gauge, EdgeGauge::Regularized { .. }) && cfg.ams_cg;
        let use_ams_nl = n_v_free == 0
            && matches!(cfg.gauge, EdgeGauge::Regularized { .. })
            && (cfg.ams_cg || n_a_free > TRANSIENT_AMS_MIN_DOFS);

        let mut iters_done = 0usize;
        if n_tot > 0 && prep.is_linear && !use_ams_lin {
            // Linear constant-dt fast-path: cache numeric Llt/Lu factor keyed on (prep.key, dt).
            // On steps k >= 1 with constant dt, skip Newton, skip tangent assembly, assemble only
            // the linear RHS (touching only conducting + nonzero-Dirichlet elements), and execute
            // a single triangular backsolve (machine-precision identical to full Newton).
            let lin_dt_key = mix_edge_u64(prep.key, cfg.dt.to_bits());
            let mut rhs = vec![0.0; n_tot];
            rhs[..n_a_free].copy_from_slice(&prep.f_pm_free);
            if f_neu.is_empty() {
                for ei in 0..n_edges {
                    if let Some(da) = prep.a_free_map[ei] {
                        rhs[da] += f_j[ei];
                    }
                }
            } else {
                for ei in 0..n_edges {
                    if let Some(da) = prep.a_free_map[ei] {
                        rhs[da] += f_j[ei] + f_neu[ei];
                    }
                }
            }
            // Conducting history RHS: +sigma/dt * (M * a_prev, C_av^T * a_prev)
            for &ei in &prep.cond_elems {
                let ec = &caches[ei];
                let coef = ec.sigma * inv_dt;
                let ap: [f64; 6] = std::array::from_fn(|m| a_prev[ec.edges[m]]);
                for m in 0..6 {
                    if let Some(am) = prep.a_free_map[ec.edges[m]] {
                        let mut acc = 0.0;
                        for n in 0..6 {
                            acc += ec.mass[m][n] * ap[n];
                        }
                        rhs[am] += coef * acc;
                    }
                }
                for k in 0..4 {
                    if let Some(vk) = prep.v_free_map[ec.nodes[k]] {
                        let mut acc = 0.0;
                        for m in 0..6 {
                            acc += ec.c_av[m][k] * ap[m];
                        }
                        rhs[n_a_free + vk] += coef * acc;
                    }
                }
            }
            // Nonzero Dirichlet A lifting (skipped completely when all dirichlet_a values are 0).
            if any_nonzero_dir_a {
                for &ei in &prep.dir_edge_elems {
                    let ec = &caches[ei];
                    let ad: [f64; 6] =
                        std::array::from_fn(|m| if prep.is_dir_a[ec.edges[m]] { a_cur[ec.edges[m]] } else { 0.0 });
                    if ad.iter().all(|&v| v == 0.0) {
                        continue;
                    }
                    let nu = prep.elem_nu_lin[ei];
                    let reg_coef = elem_reg_coef(ec, eps_reg, l_dom2);
                    let mut b_dir = [0.0; 3];
                    for m in 0..6 {
                        b_dir = add3(b_dir, scale3(ec.curls[m], ad[m]));
                    }
                    let h_dir = scale3(b_dir, nu);
                    let m_coef = reg_coef + ec.sigma * inv_dt;
                    for m in 0..6 {
                        if let Some(am) = prep.a_free_map[ec.edges[m]] {
                            let mut val = ec.vol * dot3(h_dir, ec.curls[m]);
                            if m_coef > 0.0 {
                                let mut mv = 0.0;
                                for n in 0..6 {
                                    mv += ec.mass[m][n] * ad[n];
                                }
                                val += m_coef * mv;
                            }
                            rhs[am] -= val;
                        }
                    }
                    if ec.sigma > 0.0 {
                        let coef = ec.sigma * inv_dt;
                        for k in 0..4 {
                            if let Some(vk) = prep.v_free_map[ec.nodes[k]] {
                                let mut acc = 0.0;
                                for m in 0..6 {
                                    acc += ec.c_av[m][k] * ad[m];
                                }
                                rhs[n_a_free + vk] -= coef * acc;
                            }
                        }
                    }
                }
            }
            // Nonzero Dirichlet V lifting (skipped completely when all fixed V values are 0).
            if any_nonzero_dir_v {
                for &ei in &prep.dir_v_elems {
                    let ec = &caches[ei];
                    let vd: [f64; 4] =
                        std::array::from_fn(
                            |k| {
                                if prep.is_v_fixed_cond[ec.nodes[k]] { vt_cur[ec.nodes[k]] } else { 0.0 }
                            },
                        );
                    if vd.iter().all(|&v| v == 0.0) {
                        continue;
                    }
                    let coef = ec.sigma * inv_dt;
                    for m in 0..6 {
                        if let Some(am) = prep.a_free_map[ec.edges[m]] {
                            let mut acc = 0.0;
                            for k in 0..4 {
                                acc += ec.c_av[m][k] * vd[k];
                            }
                            rhs[am] -= coef * acc;
                        }
                    }
                    for k in 0..4 {
                        if let Some(vk) = prep.v_free_map[ec.nodes[k]] {
                            let mut acc = 0.0;
                            for l in 0..4 {
                                acc += ec.k_vv[k][l] * vd[l];
                            }
                            rhs[n_a_free + vk] -= coef * acc;
                        }
                    }
                }
            }

            let sol = if let Some(sol) = sparse_cache.solve_cached_numeric_only(n_tot, lin_dt_key, &rhs) {
                sol
            } else {
                let mut trips = Vec::with_capacity(n_elems * 80);
                for (ei, ec) in caches.iter().enumerate() {
                    let nu = prep.elem_nu_lin[ei];
                    let sig = ec.sigma;
                    let reg_coef = elem_reg_coef(ec, eps_reg, l_dom2);
                    let m_coef = reg_coef + sig * inv_dt;
                    for m in 0..6 {
                        let Some(am) = prep.a_free_map[ec.edges[m]] else {
                            continue;
                        };
                        let cm = ec.curls[m];
                        for n in 0..6 {
                            if let Some(an) = prep.a_free_map[ec.edges[n]] {
                                let kaa = ec.vol * nu * dot3(cm, ec.curls[n]) + m_coef * ec.mass[m][n];
                                trips.push(Triplet::new(am, an, kaa));
                            }
                        }
                        if sig > 0.0 {
                            let coef = sig * inv_dt;
                            for k in 0..4 {
                                if let Some(vk) = prep.v_free_map[ec.nodes[k]] {
                                    let cav = coef * ec.c_av[m][k];
                                    trips.push(Triplet::new(am, n_a_free + vk, cav));
                                    trips.push(Triplet::new(n_a_free + vk, am, cav));
                                }
                            }
                        }
                    }
                    if sig > 0.0 {
                        let coef = sig * inv_dt;
                        for k in 0..4 {
                            if let Some(vk) = prep.v_free_map[ec.nodes[k]] {
                                for l in 0..4 {
                                    if let Some(vl) = prep.v_free_map[ec.nodes[l]] {
                                        trips.push(Triplet::new(n_a_free + vk, n_a_free + vl, coef * ec.k_vv[k][l]));
                                    }
                                }
                            }
                        }
                    }
                }
                solve_real_spd_or_lu_cached(n_tot, &trips, &rhs, sparse_cache, Some(lin_dt_key))?
            };
            for (ei, fm) in prep.a_free_map.iter().enumerate() {
                if let Some(d) = *fm {
                    a_cur[ei] = sol[d];
                }
            }
            for (ni, fm) in prep.v_free_map.iter().enumerate() {
                if let Some(d) = *fm {
                    vt_cur[ni] = sol[n_a_free + d];
                }
            }
            iters_done = 1;
        } else if n_tot > 0 {
            let assemble =
                |a_c: &[f64], vt_c: &[f64], with_tangent: bool| -> (Vec<f64>, f64, Vec<Triplet<usize, usize, f64>>) {
                    let mut r = vec![0.0; n_tot];
                    let mut obj = 0.0;
                    for ei in 0..n_edges {
                        if let Some(da) = prep.a_free_map[ei] {
                            let f = f_j[ei] + if f_neu.is_empty() { 0.0 } else { f_neu[ei] };
                            r[da] -= f;
                            obj -= f * a_c[ei];
                        }
                    }
                    let mut trips = if with_tangent { Vec::with_capacity(n_elems * 80) } else { Vec::new() };

                    for ec in caches {
                        let mat = &materials[ec.mat_idx];
                        let sig = ec.sigma;
                        let ae: [f64; 6] = std::array::from_fn(|m| a_c[ec.edges[m]]);
                        let da: [f64; 6] = std::array::from_fn(|m| a_c[ec.edges[m]] - a_prev[ec.edges[m]]);
                        let vte: [f64; 4] = std::array::from_fn(|k| vt_c[ec.nodes[k]]);

                        let mut b = [0.0; 3];
                        for m in 0..6 {
                            b = add3(b, scale3(ec.curls[m], ae[m]));
                        }
                        let b2 = dot3(b, b);
                        let (nu, dnu, w_bh) = eval_mat_nu(mat, b2);
                        let h = sub3(scale3(b, nu), scale3(ec.br_vec, ec.nu_rec));
                        let reg_coef = elem_reg_coef(ec, eps_reg, l_dom2);

                        obj += ec.vol * (w_bh - ec.nu_rec * dot3(ec.br_vec, b));

                        let mut diss = 0.0;
                        for m in 0..6 {
                            let mut r_m = ec.vol * dot3(h, ec.curls[m]);
                            if reg_coef > 0.0 {
                                for n in 0..6 {
                                    let val = reg_coef * ec.mass[m][n] * ae[n];
                                    r_m += val;
                                    obj += 0.5 * ae[m] * val;
                                }
                            }
                            if sig > 0.0 {
                                for n in 0..6 {
                                    let term = sig * inv_dt * ec.mass[m][n] * da[n];
                                    r_m += term;
                                    diss += da[m] * ec.mass[m][n] * da[n];
                                }
                                for k in 0..4 {
                                    let term = sig * inv_dt * ec.c_av[m][k] * vte[k];
                                    r_m += term;
                                    diss += 2.0 * da[m] * ec.c_av[m][k] * vte[k];
                                }
                            }
                            if let Some(am) = prep.a_free_map[ec.edges[m]] {
                                r[am] += r_m;
                            }
                        }
                        if sig > 0.0 {
                            for k in 0..4 {
                                let mut r_k = 0.0;
                                for m in 0..6 {
                                    r_k += sig * inv_dt * ec.c_av[m][k] * da[m];
                                }
                                for l in 0..4 {
                                    r_k += sig * inv_dt * ec.k_vv[k][l] * vte[l];
                                    diss += vte[k] * ec.k_vv[k][l] * vte[l];
                                }
                                if let Some(vk) = prep.v_free_map[ec.nodes[k]] {
                                    r[n_a_free + vk] += r_k;
                                }
                            }
                            obj += 0.5 * sig * inv_dt * diss;
                        }

                        if with_tangent {
                            let dh_db = nu + 2.0 * b2 * dnu;
                            let dnu_eff =
                                if dh_db < 0.05 * nu { (0.05 * nu - nu) / (2.0 * b2.max(1e-30)) } else { dnu };
                            let d_nu = [
                                [
                                    nu + 2.0 * dnu_eff * b[0] * b[0],
                                    2.0 * dnu_eff * b[0] * b[1],
                                    2.0 * dnu_eff * b[0] * b[2],
                                ],
                                [
                                    2.0 * dnu_eff * b[1] * b[0],
                                    nu + 2.0 * dnu_eff * b[1] * b[1],
                                    2.0 * dnu_eff * b[1] * b[2],
                                ],
                                [
                                    2.0 * dnu_eff * b[2] * b[0],
                                    2.0 * dnu_eff * b[2] * b[1],
                                    nu + 2.0 * dnu_eff * b[2] * b[2],
                                ],
                            ];
                            for m in 0..6 {
                                let Some(am) = prep.a_free_map[ec.edges[m]] else {
                                    continue;
                                };
                                let cm = ec.curls[m];
                                let dcm = [
                                    d_nu[0][0] * cm[0] + d_nu[0][1] * cm[1] + d_nu[0][2] * cm[2],
                                    d_nu[1][0] * cm[0] + d_nu[1][1] * cm[1] + d_nu[1][2] * cm[2],
                                    d_nu[2][0] * cm[0] + d_nu[2][1] * cm[1] + d_nu[2][2] * cm[2],
                                ];
                                for n in 0..6 {
                                    if let Some(an) = prep.a_free_map[ec.edges[n]] {
                                        let kaa =
                                            ec.vol * dot3(dcm, ec.curls[n]) + (reg_coef + sig * inv_dt) * ec.mass[m][n];
                                        trips.push(Triplet::new(am, an, kaa));
                                    }
                                }
                                if sig > 0.0 {
                                    for k in 0..4 {
                                        if let Some(vk) = prep.v_free_map[ec.nodes[k]] {
                                            let cav = sig * inv_dt * ec.c_av[m][k];
                                            trips.push(Triplet::new(am, n_a_free + vk, cav));
                                            trips.push(Triplet::new(n_a_free + vk, am, cav));
                                        }
                                    }
                                }
                            }
                            if sig > 0.0 {
                                for k in 0..4 {
                                    if let Some(vk) = prep.v_free_map[ec.nodes[k]] {
                                        for l in 0..4 {
                                            if let Some(vl) = prep.v_free_map[ec.nodes[l]] {
                                                trips.push(Triplet::new(
                                                    n_a_free + vk,
                                                    n_a_free + vl,
                                                    sig * inv_dt * ec.k_vv[k][l],
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    (r, obj, trips)
                };

            let mut r0_norm = 0.0;
            for it in 0..cfg.max_newton_iters.max(1) {
                let (r_free, obj0, trips) = assemble(&a_cur, &vt_cur, true);
                let r_norm = r_free.iter().map(|v| v * v).sum::<f64>().sqrt();
                if it == 0 {
                    r0_norm = r_norm.max(1e-30);
                }
                let res_target = cfg.rel_tol * r0_norm + cfg.abs_tol;
                if r_norm <= res_target {
                    iters_done = it;
                    break;
                }
                let neg_r: Vec<f64> = r_free.iter().map(|v| -v).collect();
                let d_free = if use_ams_nl || use_ams_lin {
                    match ams_solve_with_init(
                        mesh,
                        edge_mesh,
                        &prep.a_free_map,
                        n_a_free,
                        &trips,
                        &neg_r,
                        None,
                        res_target,
                        Some((caches, eps_reg, l_dom2, inv_dt)),
                    ) {
                        Ok(d) => d,
                        Err(_) => solve_real_spd_or_lu(n_tot, &trips, &neg_r, sparse_cache)?,
                    }
                } else {
                    solve_real_spd_or_lu(n_tot, &trips, &neg_r, sparse_cache)?
                };
                let mut slope = 0.0;
                let mut dnorm2 = 0.0;
                for i in 0..n_tot {
                    slope += r_free[i] * d_free[i];
                    dnorm2 += d_free[i] * d_free[i];
                }
                let mut da_full = vec![0.0; n_edges];
                let mut dvt_full = vec![0.0; n_nodes];
                for (ei, fm) in prep.a_free_map.iter().enumerate() {
                    if let Some(d) = *fm {
                        da_full[ei] = d_free[d];
                    }
                }
                for (ni, fm) in prep.v_free_map.iter().enumerate() {
                    if let Some(d) = *fm {
                        dvt_full[ni] = d_free[n_a_free + d];
                    }
                }

                let mut alpha = 1.0;
                let mut a_next = a_cur.clone();
                let mut vt_next = vt_cur.clone();
                let near_plateau = slope.abs() <= 1e-13 * (obj0.abs() + 1e-30);
                if !near_plateau {
                    for _ in 0..16 {
                        for i in 0..n_edges {
                            a_next[i] = a_cur[i] + alpha * da_full[i];
                        }
                        for i in 0..n_nodes {
                            vt_next[i] = vt_cur[i] + alpha * dvt_full[i];
                        }
                        let (r_t, obj_t, _) = assemble(&a_next, &vt_next, false);
                        let r_t_norm = r_t.iter().map(|v| v * v).sum::<f64>().sqrt();
                        if obj_t <= obj0 + 1e-4 * alpha * slope || (alpha == 1.0 && r_t_norm <= 0.5 * r_norm) {
                            break;
                        }
                        alpha *= 0.5;
                    }
                } else {
                    for i in 0..n_edges {
                        a_next[i] = a_cur[i] + da_full[i];
                    }
                    for i in 0..n_nodes {
                        vt_next[i] = vt_cur[i] + dvt_full[i];
                    }
                }
                a_cur = a_next;
                vt_cur = vt_next;
                iters_done = it + 1;

                let state_norm =
                    (a_cur.iter().map(|v| v * v).sum::<f64>() + vt_cur.iter().map(|v| v * v).sum::<f64>()).sqrt();
                if dnorm2.sqrt() <= cfg.rel_tol * (state_norm + 1e-15) {
                    break;
                }
            }
        }

        let v_cur: Vec<f64> = vt_cur.iter().map(|vt| vt * inv_dt).collect();
        let mut elem_b = Vec::with_capacity(n_elems);
        let mut elem_h = Vec::with_capacity(n_elems);
        let mut elem_je = Vec::with_capacity(n_elems);
        let mut elem_loss_density = Vec::with_capacity(n_elems);
        let mut total_eddy_loss = 0.0;
        let mut energy = 0.0;
        let mut max_b = 0.0f64;

        for ec in caches {
            let mat = &materials[ec.mat_idx];
            let mut b = [0.0; 3];
            let mut da_cen = [0.0; 3];
            let da: [f64; 6] = std::array::from_fn(|m| (a_cur[ec.edges[m]] - a_prev[ec.edges[m]]) * inv_dt);
            for m in 0..6 {
                b = add3(b, scale3(ec.curls[m], a_cur[ec.edges[m]]));
                let [ia, ib] = TET_EDGES[m];
                let wm_cen = scale3(sub3(ec.grad[ib], ec.grad[ia]), 0.25 * ec.signs[m]);
                da_cen = add3(da_cen, scale3(wm_cen, da[m]));
            }
            let b2 = dot3(b, b);
            let (nu, _, w_bh) = eval_mat_nu(mat, b2);
            let h = sub3(scale3(b, nu), scale3(ec.br_vec, ec.nu_rec));
            let w_e = if mat.pm.is_some() { mat.bh.energy_density(norm3(sub3(b, ec.br_vec))) } else { w_bh };
            energy += ec.vol * w_e;
            max_b = max_b.max(norm3(b));

            let mut je = [0.0; 3];
            let mut p_e = 0.0;
            if ec.sigma > 0.0 {
                let mut grad_v = [0.0; 3];
                for k in 0..4 {
                    grad_v = add3(grad_v, scale3(ec.grad[k], v_cur[ec.nodes[k]]));
                }
                je = scale3(add3(da_cen, grad_v), -ec.sigma);
                let ve: [f64; 4] = std::array::from_fn(|k| v_cur[ec.nodes[k]]);
                let mut t_aa = 0.0;
                let mut t_av = 0.0;
                let mut t_vv = 0.0;
                for m in 0..6 {
                    for n in 0..6 {
                        t_aa += da[m] * ec.mass[m][n] * da[n];
                    }
                    for k in 0..4 {
                        t_av += da[m] * ec.c_av[m][k] * ve[k];
                    }
                }
                for k in 0..4 {
                    for l in 0..4 {
                        t_vv += ve[k] * ec.k_vv[k][l] * ve[l];
                    }
                }
                p_e = ec.sigma * (t_aa + 2.0 * t_av + t_vv);
            }
            total_eddy_loss += p_e;
            elem_loss_density.push(p_e / ec.vol);
            elem_b.push(b);
            elem_h.push(h);
            elem_je.push(je);
        }

        *time += cfg.dt;
        *a_prev = a_cur.clone();
        *v_prev = v_cur.clone();

        Ok(EdgeTransientState {
            time: *time,
            a_edge: a_cur,
            v_node: v_cur,
            elem_b,
            elem_h,
            elem_je,
            elem_loss_density,
            total_eddy_loss,
            energy,
            max_b,
            newton_iters: iters_done,
        })
    }

    /// Advance one coupled Backward Euler step of duration `cfg.dt` [s] with voltage-forced
    /// (and/or current-forced) stranded coils.
    ///
    /// Solves the coupled field-circuit system:
    /// $$\mathbf{K}(\mathbf{a}^{n+1})\mathbf{a}^{n+1} + \frac{1}{\Delta t}\mathbf{M}_\sigma(\mathbf{a}^{n+1}-\mathbf{a}^n)
    ///   + \frac{1}{\Delta t}\mathbf{C}_{AV}\tilde{\mathbf{V}}^{n+1} - \sum_w \mathbf{c}_w I_w^{n+1}
    ///   = \mathbf{f}_{\text{PM}} + \mathbf{f}_{\text{neu}},$$
    /// $$\mathbf{C}_{AV}^T \frac{\mathbf{a}^{n+1}-\mathbf{a}^n}{\Delta t}
    ///   + \mathbf{K}_{VV}\mathbf{V}^{n+1} = 0,$$
    /// $$R_w I_w^{n+1} + L_{\text{end},w}\frac{I_w^{n+1}-I_w^n}{\Delta t}
    ///   + \frac{1}{\Delta t}\mathbf{c}_w^T(\mathbf{a}^{n+1}-\mathbf{a}^n) = V_w^{n+1}.$$
    ///
    /// For linear materials, uses an exact Schur complement $\mathbf{S}_{uv} = (R_u + L_{\text{end},u}/\Delta t)\delta_{uv}
    /// + \frac{1}{\Delta t}\mathbf{c}_u^T \mathbf{z}_v$ with cached $\mathbf{z}_v = \mathbf{A}^{-1}\mathbf{c}_v$
    /// across constant-`dt` steps. For nonlinear $B$–$H$ materials, wraps the exact tangent Schur
    /// complement inside Newton–Raphson with backtracking line search and exact KVL residual checking.
    pub fn step_voltage(
        &mut self,
        mesh: &Mesh,
        edge_mesh: &EdgeMesh,
        materials: &[MagMaterial],
        cfg: &EdgeTransientStepConfig<'_>,
        coils: &[EdgeCoilSpec<'_>],
        excitations: &[EdgeCoilExcitation],
    ) -> Result<EdgeTransientStep, String> {
        if !(cfg.dt > 0.0) {
            return Err(format!("transient time step dt must be positive, got {}", cfg.dt));
        }
        if coils.len() != excitations.len() {
            return Err(format!(
                "step_voltage coil count {} does not match excitation count {}",
                coils.len(),
                excitations.len()
            ));
        }
        let n_nodes = mesh.nodes.len();
        let n_edges = edge_mesh.n_edges();
        if self.a_prev.len() != n_edges || self.v_prev.len() != n_nodes {
            return Err("EdgeTransientSolver state size does not match mesh".into());
        }
        let n_coils = coils.len();
        if self.i_prev.len() != n_coils {
            self.i_prev.resize(n_coils, 0.0);
        }

        // Validate parameters and build full-length coupling vectors `c_w` once.
        let mut c_full: Vec<Vec<f64>> = Vec::with_capacity(n_coils);
        let mut r_vec = Vec::with_capacity(n_coils);
        let mut l_end_vec = Vec::with_capacity(n_coils);
        let mut volt_indices = Vec::new();
        let mut cur_fixed = vec![0.0; n_coils];
        let mut v_target = vec![0.0; n_coils];

        for (w, (coil, &exc)) in coils.iter().zip(excitations.iter()).enumerate() {
            if !coil.resistance.is_finite() || coil.resistance < 0.0 {
                return Err(format!("coil {w} resistance must be finite and >= 0, got {}", coil.resistance));
            }
            if !coil.l_end.is_finite() || coil.l_end < 0.0 {
                return Err(format!("coil {w} l_end must be finite and >= 0, got {}", coil.l_end));
            }
            let cw = if let Some(cv) = coil.coupling_vec {
                if cv.len() != n_edges {
                    return Err(format!(
                        "coil {w} coupling_vec length {} does not match n_edges {n_edges}",
                        cv.len()
                    ));
                }
                cv.to_vec()
            } else if let Some(js) = coil.unit_js {
                edge_unit_load_vector(mesh, edge_mesh, js)?
            } else {
                vec![0.0; n_edges]
            };
            c_full.push(cw);
            r_vec.push(coil.resistance);
            l_end_vec.push(coil.l_end);
            match exc {
                EdgeCoilExcitation::Current(iv) => cur_fixed[w] = iv,
                EdgeCoilExcitation::Voltage(vv) => {
                    volt_indices.push(w);
                    v_target[w] = vv;
                }
            }
        }

        // Delegate pure current-driven calls to `step()` and populate voltage/loss channels.
        if volt_indices.is_empty() {
            let mut f_j = vec![0.0; n_edges];
            for (w, cw) in c_full.iter().enumerate() {
                let iv = cur_fixed[w];
                if iv != 0.0 {
                    for (dst, &cv) in f_j.iter_mut().zip(cw.iter()) {
                        *dst += iv * cv;
                    }
                }
            }
            let phi_prev: Vec<f64> = c_full.iter().map(|cw| cw.iter().zip(&self.a_prev).map(|(c, a)| c * a).sum()).collect();
            let i_prev_snap = self.i_prev.clone();
            let cfg_cur = EdgeTransientStepConfig { precomputed_f_j: Some(&f_j), elem_js: None, ..*cfg };
            let st = self.step(mesh, edge_mesh, materials, &cfg_cur)?;
            let inv_dt = 1.0 / cfg.dt;
            let mut flux_linkages = Vec::with_capacity(n_coils);
            let mut voltages = Vec::with_capacity(n_coils);
            let mut copper_losses = Vec::with_capacity(n_coils);
            for w in 0..n_coils {
                let phi_new: f64 = c_full[w].iter().zip(&st.a_edge).map(|(c, a)| c * a).sum();
                let iw = cur_fixed[w];
                let vw = r_vec[w] * iw
                    + l_end_vec[w] * (iw - i_prev_snap[w]) * inv_dt
                    + (phi_new - phi_prev[w]) * inv_dt;
                flux_linkages.push(phi_new);
                voltages.push(vw);
                copper_losses.push(r_vec[w] * iw * iw);
            }
            let eddy_loss_w = st.total_eddy_loss;
            self.i_prev = cur_fixed.clone();
            return Ok(EdgeTransientStep {
                state: st,
                currents: cur_fixed,
                voltages,
                flux_linkages,
                copper_losses,
                eddy_loss_w,
                max_voltage_residual: 0.0,
            });
        }

        self.prepare(mesh, edge_mesh, materials, cfg)?;
        let Self { time, a_prev, v_prev, i_prev, sparse_cache, prepared, lin_schur } = self;
        let prep = prepared.as_ref().expect("EdgeTransientPrepared initialized");
        let caches = &prep.caches;
        let n_elems = caches.len();
        let inv_dt = 1.0 / cfg.dt;
        let n_a_free = prep.n_a_free;
        let n_v_free = prep.n_v_free;
        let n_tot = n_a_free + n_v_free;
        let n_volt = volt_indices.len();
        let l_dom = mesh_domain_diag(mesh);
        let l_dom2 = l_dom * l_dom;
        let eps_reg = match cfg.gauge {
            EdgeGauge::TreeCotree => 0.0,
            EdgeGauge::Regularized { eps_rel } | EdgeGauge::TreeCotreePlusReg { eps_rel } => eps_rel.max(0.0),
        };

        // Current Dirichlet edge and voltage values (read fresh every step).
        let mut a_cur = a_prev.clone();
        for ei in 0..n_edges {
            if prep.is_tree_edge[ei] && !prep.is_dir_a[ei] {
                a_cur[ei] = 0.0;
            }
        }
        let mut any_nonzero_dir_a = false;
        for bc in cfg.dirichlet_a {
            a_cur[bc.edge] = bc.value;
            if bc.value != 0.0 {
                any_nonzero_dir_a = true;
            }
        }
        let mut vt_cur: Vec<f64> = v_prev.iter().map(|v| v * cfg.dt).collect();
        for i in 0..n_nodes {
            if prep.is_v_fixed_cond[i] || !prep.is_cond_node[i] {
                vt_cur[i] = 0.0;
            }
        }
        let mut any_nonzero_dir_v = false;
        for bc in cfg.dirichlet_v {
            let i = bc.node as usize;
            if prep.is_cond_node[i] {
                vt_cur[i] = bc.value * cfg.dt;
                if bc.value != 0.0 {
                    any_nonzero_dir_v = true;
                }
            }
        }

        // Fixed RHS from current-forced coils, optional `precomputed_f_j` / `elem_js` / `js_fn`, and Neumann faces.
        let (f_j_owned, f_neu) = if let Some(pf) = cfg.precomputed_f_j {
            if pf.len() != n_edges {
                return Err(format!("precomputed_f_j length {} does not match n_edges {n_edges}", pf.len()));
            }
            let (_, fn_v) = if cfg.neumann_h.is_empty() {
                (Vec::new(), Vec::new())
            } else {
                assemble_static_edge_rhs(mesh, caches, n_edges, None, None, cfg.neumann_h)?
            };
            (None, fn_v)
        } else {
            let (fj, fn_v) = assemble_static_edge_rhs(mesh, caches, n_edges, cfg.elem_js, cfg.js_fn, cfg.neumann_h)?;
            (Some(fj), fn_v)
        };
        let f_ext: &[f64] = cfg.precomputed_f_j.unwrap_or_else(|| f_j_owned.as_deref().unwrap());
        let mut f_fixed = f_ext.to_vec();
        for (w, cw) in c_full.iter().enumerate() {
            if matches!(excitations[w], EdgeCoilExcitation::Current(_)) && cur_fixed[w] != 0.0 {
                for (dst, &cv) in f_fixed.iter_mut().zip(cw.iter()) {
                    *dst += cur_fixed[w] * cv;
                }
            }
        }

        // Previous coil flux linkages Phi_w^n = c_w^T a^n and effective voltage V_eff,w = V_w + (L_end/dt) I_w^n.
        let phi_prev: Vec<f64> = c_full.iter().map(|cw| cw.iter().zip(a_prev.iter()).map(|(c, a)| c * a).sum()).collect();
        let d_rl: Vec<f64> = (0..n_coils).map(|w| r_vec[w] + l_end_vec[w] * inv_dt).collect();
        let v_eff: Vec<f64> = (0..n_coils).map(|w| v_target[w] + l_end_vec[w] * inv_dt * i_prev[w]).collect();

        // Build free-DOF coupling vectors (zeros on `V_tilde` rows).
        let mut c_free_volt: Vec<Vec<f64>> = Vec::with_capacity(n_volt);
        let mut c_dir_prev_diff: Vec<f64> = Vec::with_capacity(n_volt);
        for &w in &volt_indices {
            let mut cf = vec![0.0; n_tot];
            let mut dir_dot_new = 0.0;
            for (ei, fm) in prep.a_free_map.iter().enumerate() {
                if let Some(da) = *fm {
                    cf[da] = c_full[w][ei];
                } else {
                    dir_dot_new += c_full[w][ei] * a_cur[ei];
                }
            }
            c_free_volt.push(cf);
            c_dir_prev_diff.push(phi_prev[w] - dir_dot_new);
        }

        let mut i_sol = cur_fixed.clone();
        for &w in &volt_indices {
            i_sol[w] = i_prev[w];
        }
        let use_ams_lin = n_v_free == 0 && matches!(cfg.gauge, EdgeGauge::Regularized { .. }) && cfg.ams_cg;
        let use_ams_nl = n_v_free == 0
            && matches!(cfg.gauge, EdgeGauge::Regularized { .. })
            && (cfg.ams_cg || n_a_free > TRANSIENT_AMS_MIN_DOFS);

        let mut iters_done = 0usize;
        if n_tot == 0 {
            // Degenerate zero-free-DOF case: purely algebraic RL circuit.
            for &w in &volt_indices {
                if d_rl[w] <= 0.0 {
                    return Err(format!("coil {w} has zero resistance, zero l_end, and no free field DOFs"));
                }
                let dir_diff = phi_prev[w]
                    - c_full[w].iter().zip(a_cur.iter()).map(|(c, a)| c * a).sum::<f64>();
                i_sol[w] = (v_eff[w] + dir_diff * inv_dt) / d_rl[w];
            }
            iters_done = 1;
        } else if prep.is_linear && !use_ams_lin {
            // Linear constant-dt Schur fast path: cache numeric factor, z_w = A_mat^{-1} c_w, and S.
            let lin_dt_key = mix_edge_u64(prep.key, cfg.dt.to_bits());
            let mut schur_key = mix_edge_u64(lin_dt_key, n_volt as u64);
            for &w in &volt_indices {
                schur_key = mix_edge_u64(schur_key, w as u64);
                schur_key = mix_edge_u64(schur_key, d_rl[w].to_bits());
                schur_key = mix_edge_u64(schur_key, c_full[w].len() as u64);
                for &cv in &c_full[w] {
                    schur_key = mix_edge_u64(schur_key, cv.to_bits());
                }
            }

            // Assemble linear RHS b_rhs (history + PM + fixed currents + Neumann + Dirichlet lifting).
            let mut rhs = vec![0.0; n_tot];
            rhs[..n_a_free].copy_from_slice(&prep.f_pm_free);
            if f_neu.is_empty() {
                for ei in 0..n_edges {
                    if let Some(da) = prep.a_free_map[ei] {
                        rhs[da] += f_fixed[ei];
                    }
                }
            } else {
                for ei in 0..n_edges {
                    if let Some(da) = prep.a_free_map[ei] {
                        rhs[da] += f_fixed[ei] + f_neu[ei];
                    }
                }
            }
            for &ei in &prep.cond_elems {
                let ec = &caches[ei];
                let coef = ec.sigma * inv_dt;
                let ap: [f64; 6] = std::array::from_fn(|m| a_prev[ec.edges[m]]);
                for m in 0..6 {
                    if let Some(am) = prep.a_free_map[ec.edges[m]] {
                        let mut acc = 0.0;
                        for n in 0..6 {
                            acc += ec.mass[m][n] * ap[n];
                        }
                        rhs[am] += coef * acc;
                    }
                }
                for k in 0..4 {
                    if let Some(vk) = prep.v_free_map[ec.nodes[k]] {
                        let mut acc = 0.0;
                        for m in 0..6 {
                            acc += ec.c_av[m][k] * ap[m];
                        }
                        rhs[n_a_free + vk] += coef * acc;
                    }
                }
            }
            if any_nonzero_dir_a {
                for &ei in &prep.dir_edge_elems {
                    let ec = &caches[ei];
                    let ad: [f64; 6] =
                        std::array::from_fn(|m| if prep.is_dir_a[ec.edges[m]] { a_cur[ec.edges[m]] } else { 0.0 });
                    if ad.iter().all(|&v| v == 0.0) {
                        continue;
                    }
                    let nu = prep.elem_nu_lin[ei];
                    let reg_coef = elem_reg_coef(ec, eps_reg, l_dom2);
                    let mut b_dir = [0.0; 3];
                    for m in 0..6 {
                        b_dir = add3(b_dir, scale3(ec.curls[m], ad[m]));
                    }
                    let h_dir = scale3(b_dir, nu);
                    let m_coef = reg_coef + ec.sigma * inv_dt;
                    for m in 0..6 {
                        if let Some(am) = prep.a_free_map[ec.edges[m]] {
                            let mut val = ec.vol * dot3(h_dir, ec.curls[m]);
                            if m_coef > 0.0 {
                                let mut mv = 0.0;
                                for n in 0..6 {
                                    mv += ec.mass[m][n] * ad[n];
                                }
                                val += m_coef * mv;
                            }
                            rhs[am] -= val;
                        }
                    }
                    if ec.sigma > 0.0 {
                        let coef = ec.sigma * inv_dt;
                        for k in 0..4 {
                            if let Some(vk) = prep.v_free_map[ec.nodes[k]] {
                                let mut acc = 0.0;
                                for m in 0..6 {
                                    acc += ec.c_av[m][k] * ad[m];
                                }
                                rhs[n_a_free + vk] -= coef * acc;
                            }
                        }
                    }
                }
            }
            if any_nonzero_dir_v {
                for &ei in &prep.dir_v_elems {
                    let ec = &caches[ei];
                    let vd: [f64; 4] = std::array::from_fn(|k| {
                        if prep.is_v_fixed_cond[ec.nodes[k]] { vt_cur[ec.nodes[k]] } else { 0.0 }
                    });
                    if vd.iter().all(|&v| v == 0.0) {
                        continue;
                    }
                    let coef = ec.sigma * inv_dt;
                    for m in 0..6 {
                        if let Some(am) = prep.a_free_map[ec.edges[m]] {
                            let mut acc = 0.0;
                            for k in 0..4 {
                                acc += ec.c_av[m][k] * vd[k];
                            }
                            rhs[am] -= coef * acc;
                        }
                    }
                    for k in 0..4 {
                        if let Some(vk) = prep.v_free_map[ec.nodes[k]] {
                            let mut acc = 0.0;
                            for l in 0..4 {
                                acc += ec.k_vv[k][l] * vd[l];
                            }
                            rhs[n_a_free + vk] -= coef * acc;
                        }
                    }
                }
            }

            let x0 = if let Some(x0) = sparse_cache.solve_cached_numeric_only(n_tot, lin_dt_key, &rhs) {
                x0
            } else {
                let mut trips = Vec::with_capacity(n_elems * 80);
                for (ei, ec) in caches.iter().enumerate() {
                    let nu = prep.elem_nu_lin[ei];
                    let sig = ec.sigma;
                    let reg_coef = elem_reg_coef(ec, eps_reg, l_dom2);
                    let m_coef = reg_coef + sig * inv_dt;
                    for m in 0..6 {
                        let Some(am) = prep.a_free_map[ec.edges[m]] else {
                            continue;
                        };
                        let cm = ec.curls[m];
                        for n in 0..6 {
                            if let Some(an) = prep.a_free_map[ec.edges[n]] {
                                let kaa = ec.vol * nu * dot3(cm, ec.curls[n]) + m_coef * ec.mass[m][n];
                                trips.push(Triplet::new(am, an, kaa));
                            }
                        }
                        if sig > 0.0 {
                            let coef = sig * inv_dt;
                            for k in 0..4 {
                                if let Some(vk) = prep.v_free_map[ec.nodes[k]] {
                                    let cav = coef * ec.c_av[m][k];
                                    trips.push(Triplet::new(am, n_a_free + vk, cav));
                                    trips.push(Triplet::new(n_a_free + vk, am, cav));
                                }
                            }
                        }
                    }
                    if sig > 0.0 {
                        let coef = sig * inv_dt;
                        for k in 0..4 {
                            if let Some(vk) = prep.v_free_map[ec.nodes[k]] {
                                for l in 0..4 {
                                    if let Some(vl) = prep.v_free_map[ec.nodes[l]] {
                                        trips.push(Triplet::new(n_a_free + vk, n_a_free + vl, coef * ec.k_vv[k][l]));
                                    }
                                }
                            }
                        }
                    }
                }
                *lin_schur = None;
                solve_real_spd_or_lu_cached(n_tot, &trips, &rhs, sparse_cache, Some(lin_dt_key))?
            };

            let cache_ok = lin_schur.as_ref().is_some_and(|sc| {
                sc.key == schur_key && sc.n_tot == n_tot && sc.volt_indices == volt_indices
            });
            if !cache_ok {
                let mut z_cols = Vec::with_capacity(n_volt);
                for cf in &c_free_volt {
                    let z = sparse_cache
                        .solve_cached_numeric_only(n_tot, lin_dt_key, cf)
                        .ok_or_else(|| "missing cached factor for linear Schur complement".to_string())?;
                    z_cols.push(z);
                }
                let mut schur_mat = vec![0.0; n_volt * n_volt];
                for u in 0..n_volt {
                    let wu = volt_indices[u];
                    for v in u..n_volt {
                        let ct_z: f64 = c_free_volt[u].iter().zip(&z_cols[v]).map(|(c, z)| c * z).sum();
                        let val = ct_z * inv_dt + if u == v { d_rl[wu] } else { 0.0 };
                        schur_mat[u * n_volt + v] = val;
                        schur_mat[v * n_volt + u] = val;
                    }
                }
                *lin_schur = Some(EdgeLinSchurCache {
                    key: schur_key,
                    n_tot,
                    volt_indices: volt_indices.clone(),
                    z_cols,
                    schur_mat,
                });
            }
            let sc = lin_schur.as_ref().unwrap();
            let mut rhs_i = vec![0.0; n_volt];
            for u in 0..n_volt {
                let wu = volt_indices[u];
                let ct_x0: f64 = c_free_volt[u].iter().zip(&x0).map(|(c, x)| c * x).sum();
                rhs_i[u] = v_eff[wu] + (c_dir_prev_diff[u] - ct_x0) * inv_dt;
            }
            let i_volt = crate::math::solve_dense_real(&sc.schur_mat, &rhs_i, n_volt)
                .ok_or_else(|| "3D voltage-coil Schur complement matrix is singular".to_string())?;
            let mut x_final = x0;
            for (u, &iv) in i_volt.iter().enumerate() {
                i_sol[volt_indices[u]] = iv;
                for (dst, &zv) in x_final.iter_mut().zip(&sc.z_cols[u]) {
                    *dst += zv * iv;
                }
            }
            for (ei, fm) in prep.a_free_map.iter().enumerate() {
                if let Some(d) = *fm {
                    a_cur[ei] = x_final[d];
                }
            }
            for (ni, fm) in prep.v_free_map.iter().enumerate() {
                if let Some(d) = *fm {
                    vt_cur[ni] = x_final[n_a_free + d];
                }
            }
            iters_done = 1;
        } else {
            // Nonlinear B-H (or AMS-CG linear) coupled Newton-Raphson with exact tangent Schur complement.
            let all_d_rl_pos = volt_indices.iter().all(|&w| d_rl[w] > 0.0);
            let assemble = |a_c: &[f64],
                            vt_c: &[f64],
                            with_tangent: bool|
             -> (Vec<f64>, f64, Vec<Triplet<usize, usize, f64>>) {
                let mut r = vec![0.0; n_tot];
                let mut obj = 0.0;
                for ei in 0..n_edges {
                    if let Some(da) = prep.a_free_map[ei] {
                        let f = f_fixed[ei] + if f_neu.is_empty() { 0.0 } else { f_neu[ei] };
                        r[da] -= f;
                        obj -= f * a_c[ei];
                    }
                }
                let mut trips = if with_tangent { Vec::with_capacity(n_elems * 80) } else { Vec::new() };
                for ec in caches {
                    let mat = &materials[ec.mat_idx];
                    let sig = ec.sigma;
                    let ae: [f64; 6] = std::array::from_fn(|m| a_c[ec.edges[m]]);
                    let da: [f64; 6] = std::array::from_fn(|m| a_c[ec.edges[m]] - a_prev[ec.edges[m]]);
                    let vte: [f64; 4] = std::array::from_fn(|k| vt_c[ec.nodes[k]]);

                    let mut b = [0.0; 3];
                    for m in 0..6 {
                        b = add3(b, scale3(ec.curls[m], ae[m]));
                    }
                    let b2 = dot3(b, b);
                    let (nu, dnu, w_bh) = eval_mat_nu(mat, b2);
                    let h = sub3(scale3(b, nu), scale3(ec.br_vec, ec.nu_rec));
                    let reg_coef = elem_reg_coef(ec, eps_reg, l_dom2);
                    obj += ec.vol * (w_bh - ec.nu_rec * dot3(ec.br_vec, b));

                    let mut diss = 0.0;
                    for m in 0..6 {
                        let mut r_m = ec.vol * dot3(h, ec.curls[m]);
                        if reg_coef > 0.0 {
                            for n in 0..6 {
                                let val = reg_coef * ec.mass[m][n] * ae[n];
                                r_m += val;
                                obj += 0.5 * ae[m] * val;
                            }
                        }
                        if sig > 0.0 {
                            for n in 0..6 {
                                let term = sig * inv_dt * ec.mass[m][n] * da[n];
                                r_m += term;
                                diss += da[m] * ec.mass[m][n] * da[n];
                            }
                            for k in 0..4 {
                                let term = sig * inv_dt * ec.c_av[m][k] * vte[k];
                                r_m += term;
                                diss += 2.0 * da[m] * ec.c_av[m][k] * vte[k];
                            }
                        }
                        if let Some(am) = prep.a_free_map[ec.edges[m]] {
                            r[am] += r_m;
                        }
                    }
                    if sig > 0.0 {
                        for k in 0..4 {
                            let mut r_k = 0.0;
                            for m in 0..6 {
                                r_k += sig * inv_dt * ec.c_av[m][k] * da[m];
                            }
                            for l in 0..4 {
                                r_k += sig * inv_dt * ec.k_vv[k][l] * vte[l];
                                diss += vte[k] * ec.k_vv[k][l] * vte[l];
                            }
                            if let Some(vk) = prep.v_free_map[ec.nodes[k]] {
                                r[n_a_free + vk] += r_k;
                            }
                        }
                        obj += 0.5 * sig * inv_dt * diss;
                    }

                    if with_tangent {
                        let dh_db = nu + 2.0 * b2 * dnu;
                        let dnu_eff =
                            if dh_db < 0.05 * nu { (0.05 * nu - nu) / (2.0 * b2.max(1e-30)) } else { dnu };
                        let d_nu = [
                            [
                                nu + 2.0 * dnu_eff * b[0] * b[0],
                                2.0 * dnu_eff * b[0] * b[1],
                                2.0 * dnu_eff * b[0] * b[2],
                            ],
                            [
                                2.0 * dnu_eff * b[1] * b[0],
                                nu + 2.0 * dnu_eff * b[1] * b[1],
                                2.0 * dnu_eff * b[1] * b[2],
                            ],
                            [
                                2.0 * dnu_eff * b[2] * b[0],
                                2.0 * dnu_eff * b[2] * b[1],
                                nu + 2.0 * dnu_eff * b[2] * b[2],
                            ],
                        ];
                        for m in 0..6 {
                            let Some(am) = prep.a_free_map[ec.edges[m]] else {
                                continue;
                            };
                            let cm = ec.curls[m];
                            let dcm = [
                                d_nu[0][0] * cm[0] + d_nu[0][1] * cm[1] + d_nu[0][2] * cm[2],
                                d_nu[1][0] * cm[0] + d_nu[1][1] * cm[1] + d_nu[1][2] * cm[2],
                                d_nu[2][0] * cm[0] + d_nu[2][1] * cm[1] + d_nu[2][2] * cm[2],
                            ];
                            for n in 0..6 {
                                if let Some(an) = prep.a_free_map[ec.edges[n]] {
                                    let kaa =
                                        ec.vol * dot3(dcm, ec.curls[n]) + (reg_coef + sig * inv_dt) * ec.mass[m][n];
                                    trips.push(Triplet::new(am, an, kaa));
                                }
                            }
                            if sig > 0.0 {
                                for k in 0..4 {
                                    if let Some(vk) = prep.v_free_map[ec.nodes[k]] {
                                        let cav = sig * inv_dt * ec.c_av[m][k];
                                        trips.push(Triplet::new(am, n_a_free + vk, cav));
                                        trips.push(Triplet::new(n_a_free + vk, am, cav));
                                    }
                                }
                            }
                        }
                        if sig > 0.0 {
                            for k in 0..4 {
                                if let Some(vk) = prep.v_free_map[ec.nodes[k]] {
                                    for l in 0..4 {
                                        if let Some(vl) = prep.v_free_map[ec.nodes[l]] {
                                            trips.push(Triplet::new(
                                                n_a_free + vk,
                                                n_a_free + vl,
                                                sig * inv_dt * ec.k_vv[k][l],
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                (r, obj, trips)
            };

            let eval_residuals = |a_c: &[f64], vt_c: &[f64], i_c: &[f64], with_tangent: bool| {
                let (mut r_x, obj_f, trips) = assemble(a_c, vt_c, with_tangent);
                for (u, &w) in volt_indices.iter().enumerate() {
                    let iw = i_c[w];
                    for (d, &cv) in c_free_volt[u].iter().enumerate() {
                        r_x[d] -= iw * cv;
                    }
                }
                let mut r_i = vec![0.0; n_volt];
                let mut v_rem = vec![0.0; n_volt];
                for (u, &w) in volt_indices.iter().enumerate() {
                    let phi_w: f64 = c_full[w].iter().zip(a_c.iter()).map(|(c, a)| c * a).sum();
                    let rem = v_eff[w] - (phi_w - phi_prev[w]) * inv_dt;
                    v_rem[u] = rem;
                    r_i[u] = d_rl[w] * i_c[w] - rem;
                }
                (r_x, r_i, v_rem, obj_f, trips)
            };

            let mut r0_x_norm = 0.0;
            let mut r0_i_norm = 0.0;
            let v_scale = volt_indices.iter().map(|&w| v_eff[w].abs()).fold(0.0_f64, f64::max).max(1.0);
            let iter_key_base = mix_edge_u64(prep.key, cfg.dt.to_bits());

            for it in 0..cfg.max_newton_iters.max(1) {
                let iter_key = mix_edge_u64(iter_key_base, it as u64);
                let (r_x, r_i, v_rem, obj_f, trips) = eval_residuals(&a_cur, &vt_cur, &i_sol, true);
                let rx_norm = r_x.iter().map(|v| v * v).sum::<f64>().sqrt();
                let ri_norm = r_i.iter().map(|v| v * v).sum::<f64>().sqrt();
                if it == 0 {
                    r0_x_norm = rx_norm.max(1e-30);
                    r0_i_norm = ri_norm.max(v_scale).max(1e-30);
                    // Ensure at least one solve if all initial residuals appear zero only due to R_w I = 0
                }
                let x_tol = cfg.rel_tol * r0_x_norm + cfg.abs_tol;
                let v_tol = cfg.rel_tol * r0_i_norm + cfg.abs_tol;
                if rx_norm <= x_tol && ri_norm <= v_tol {
                    iters_done = it;
                    break;
                }

                let neg_rx: Vec<f64> = r_x.iter().map(|v| -v).collect();
                let (dx0, z_cols) = if use_ams_nl || use_ams_lin {
                    let mut used_ams = true;
                    let dx0_try = ams_solve_with_init(
                        mesh,
                        edge_mesh,
                        &prep.a_free_map,
                        n_a_free,
                        &trips,
                        &neg_rx,
                        None,
                        x_tol,
                        Some((caches, eps_reg, l_dom2, inv_dt)),
                    );
                    let mut z_try = Vec::with_capacity(n_volt);
                    let dx0_res = match dx0_try {
                        Ok(d) => {
                            for cf in &c_free_volt {
                                match ams_solve_with_init(
                                    mesh,
                                    edge_mesh,
                                    &prep.a_free_map,
                                    n_a_free,
                                    &trips,
                                    cf,
                                    None,
                                    x_tol,
                                    Some((caches, eps_reg, l_dom2, inv_dt)),
                                ) {
                                    Ok(z) => z_try.push(z),
                                    Err(_) => {
                                        used_ams = false;
                                        break;
                                    }
                                }
                            }
                            Some(d)
                        }
                        Err(_) => {
                            used_ams = false;
                            None
                        }
                    };
                    if used_ams && let Some(d) = dx0_res {
                        (d, z_try)
                    } else {
                        let d = solve_real_spd_or_lu_cached(n_tot, &trips, &neg_rx, sparse_cache, Some(iter_key))?;
                        let mut z_cols = Vec::with_capacity(n_volt);
                        for cf in &c_free_volt {
                            z_cols.push(
                                sparse_cache
                                    .solve_cached_numeric_only(n_tot, iter_key, cf)
                                    .ok_or_else(|| "missing cached factor for nonlinear Schur solve".to_string())?,
                            );
                        }
                        (d, z_cols)
                    }
                } else {
                    let d = solve_real_spd_or_lu_cached(n_tot, &trips, &neg_rx, sparse_cache, Some(iter_key))?;
                    let mut z_cols = Vec::with_capacity(n_volt);
                    for cf in &c_free_volt {
                        z_cols.push(
                            sparse_cache
                                .solve_cached_numeric_only(n_tot, iter_key, cf)
                                .ok_or_else(|| "missing cached factor for nonlinear Schur solve".to_string())?,
                        );
                    }
                    (d, z_cols)
                };

                let mut schur_mat = vec![0.0; n_volt * n_volt];
                let mut rhs_di = vec![0.0; n_volt];
                for u in 0..n_volt {
                    let wu = volt_indices[u];
                    let ct_dx0: f64 = c_free_volt[u].iter().zip(&dx0).map(|(c, d)| c * d).sum();
                    rhs_di[u] = -r_i[u] - ct_dx0 * inv_dt;
                    for v in u..n_volt {
                        let ct_z: f64 = c_free_volt[u].iter().zip(&z_cols[v]).map(|(c, z)| c * z).sum();
                        let val = ct_z * inv_dt + if u == v { d_rl[wu] } else { 0.0 };
                        schur_mat[u * n_volt + v] = val;
                        schur_mat[v * n_volt + u] = val;
                    }
                }
                let di_volt = crate::math::solve_dense_real(&schur_mat, &rhs_di, n_volt)
                    .ok_or_else(|| "3D nonlinear voltage-coil Schur complement matrix is singular".to_string())?;
                if it == 0 {
                    // Scale field residual baseline by actual coil load ||C * (I + dI)|| so an
                    // initially quiescent step (a_prev = 0, I_prev = 0, V != 0) never under-scales r0_x.
                    let mut c_di = vec![0.0; n_tot];
                    for (u, &w) in volt_indices.iter().enumerate() {
                        let iw = i_sol[w] + di_volt[u];
                        for (dst, &cv) in c_di.iter_mut().zip(&c_free_volt[u]) {
                            *dst += iw * cv;
                        }
                    }
                    let c_di_norm = c_di.iter().map(|v| v * v).sum::<f64>().sqrt();
                    let f_pm_norm = prep.f_pm_free.iter().map(|v| v * v).sum::<f64>().sqrt();
                    r0_x_norm = r0_x_norm.max(c_di_norm).max(f_pm_norm);
                }
                let x_tol = cfg.rel_tol * r0_x_norm + cfg.abs_tol;
                let mut dx = dx0;
                for (u, &di) in di_volt.iter().enumerate() {
                    for (dst, &zv) in dx.iter_mut().zip(&z_cols[u]) {
                        *dst += zv * di;
                    }
                }

                let mut da_full = vec![0.0; n_edges];
                let mut dvt_full = vec![0.0; n_nodes];
                for (ei, fm) in prep.a_free_map.iter().enumerate() {
                    if let Some(d) = *fm {
                        da_full[ei] = dx[d];
                    }
                }
                for (ni, fm) in prep.v_free_map.iter().enumerate() {
                    if let Some(d) = *fm {
                        dvt_full[ni] = dx[n_a_free + d];
                    }
                }

                // Condensed strictly-convex potential merit Psi(x) when all D_RL > 0, plus exact
                // residual reduction acceptance at full Newton step alpha = 1 so IEEE-754 cancellation
                // in Psi(x) near convergence never stalls quadratic convergence.
                let merit_cur = 0.5
                    * (rx_norm * rx_norm / (r0_x_norm * r0_x_norm)
                        + ri_norm * ri_norm / (r0_i_norm * r0_i_norm));
                let (psi0, slope_psi) = if all_d_rl_pos {
                    let mut p = obj_f;
                    let mut grad_psi = r_x.clone();
                    for (u, &w) in volt_indices.iter().enumerate() {
                        p += 0.5 * cfg.dt * v_rem[u] * v_rem[u] / d_rl[w];
                        let corr = r_i[u] / d_rl[w];
                        for (d, &cv) in c_free_volt[u].iter().enumerate() {
                            grad_psi[d] += corr * cv;
                        }
                    }
                    let sl: f64 = grad_psi.iter().zip(&dx).map(|(g, d)| g * d).sum();
                    (p, sl)
                } else {
                    (0.0, 0.0)
                };

                let mut alpha = 1.0;
                let mut a_next = a_cur.clone();
                let mut vt_next = vt_cur.clone();
                let mut i_next = i_sol.clone();
                let mut accepted_rx_norm = rx_norm;
                let mut accepted_ri_norm = ri_norm;
                for _ in 0..16 {
                    for i in 0..n_edges {
                        a_next[i] = a_cur[i] + alpha * da_full[i];
                    }
                    for i in 0..n_nodes {
                        vt_next[i] = vt_cur[i] + alpha * dvt_full[i];
                    }
                    if all_d_rl_pos {
                        for &w in &volt_indices {
                            let phi_w: f64 = c_full[w].iter().zip(a_next.iter()).map(|(c, a)| c * a).sum();
                            let rem = v_eff[w] - (phi_w - phi_prev[w]) * inv_dt;
                            i_next[w] = rem / d_rl[w];
                        }
                    } else {
                        for (u, &w) in volt_indices.iter().enumerate() {
                            i_next[w] = i_sol[w] + alpha * di_volt[u];
                        }
                    }
                    let (rx_t, ri_t, vrem_t, obj_t, _) = eval_residuals(&a_next, &vt_next, &i_next, false);
                    let rx_tn = rx_t.iter().map(|v| v * v).sum::<f64>().sqrt();
                    let ri_tn = ri_t.iter().map(|v| v * v).sum::<f64>().sqrt();
                    let merit_t = 0.5
                        * (rx_tn * rx_tn / (r0_x_norm * r0_x_norm)
                            + ri_tn * ri_tn / (r0_i_norm * r0_i_norm));
                    let psi_ok = if all_d_rl_pos {
                        let mut psi_t = obj_t;
                        for (u, &w) in volt_indices.iter().enumerate() {
                            psi_t += 0.5 * cfg.dt * vrem_t[u] * vrem_t[u] / d_rl[w];
                        }
                        psi_t <= psi0 + 1e-4 * alpha * slope_psi
                    } else {
                        false
                    };
                    if psi_ok
                        || merit_t <= (1.0 - 1e-4 * alpha) * merit_cur
                        || (alpha == 1.0 && rx_tn <= 0.5 * rx_norm && ri_tn <= v_tol.max(0.5 * ri_norm))
                        || (rx_tn <= x_tol && ri_tn <= v_tol)
                    {
                        accepted_rx_norm = rx_tn;
                        accepted_ri_norm = ri_tn;
                        break;
                    }
                    alpha *= 0.5;
                }
                a_cur = a_next;
                vt_cur = vt_next;
                i_sol = i_next;
                iters_done = it + 1;

                if accepted_rx_norm <= x_tol && accepted_ri_norm <= v_tol {
                    break;
                }
            }
        }

        // Recover B, H, J_e, eddy loss, and energy.
        let v_cur: Vec<f64> = vt_cur.iter().map(|vt| vt * inv_dt).collect();
        let mut elem_b = Vec::with_capacity(n_elems);
        let mut elem_h = Vec::with_capacity(n_elems);
        let mut elem_je = Vec::with_capacity(n_elems);
        let mut elem_loss_density = Vec::with_capacity(n_elems);
        let mut total_eddy_loss = 0.0;
        let mut energy = 0.0;
        let mut max_b = 0.0f64;

        for ec in caches {
            let mat = &materials[ec.mat_idx];
            let mut b = [0.0; 3];
            let mut da_cen = [0.0; 3];
            let da: [f64; 6] = std::array::from_fn(|m| (a_cur[ec.edges[m]] - a_prev[ec.edges[m]]) * inv_dt);
            for m in 0..6 {
                b = add3(b, scale3(ec.curls[m], a_cur[ec.edges[m]]));
                let [ia, ib] = TET_EDGES[m];
                let wm_cen = scale3(sub3(ec.grad[ib], ec.grad[ia]), 0.25 * ec.signs[m]);
                da_cen = add3(da_cen, scale3(wm_cen, da[m]));
            }
            let b2 = dot3(b, b);
            let (nu, _, w_bh) = eval_mat_nu(mat, b2);
            let h = sub3(scale3(b, nu), scale3(ec.br_vec, ec.nu_rec));
            let w_e = if mat.pm.is_some() { mat.bh.energy_density(norm3(sub3(b, ec.br_vec))) } else { w_bh };
            energy += ec.vol * w_e;
            max_b = max_b.max(norm3(b));

            let mut je = [0.0; 3];
            let mut p_e = 0.0;
            if ec.sigma > 0.0 {
                let mut grad_v = [0.0; 3];
                for k in 0..4 {
                    grad_v = add3(grad_v, scale3(ec.grad[k], v_cur[ec.nodes[k]]));
                }
                je = scale3(add3(da_cen, grad_v), -ec.sigma);
                let ve: [f64; 4] = std::array::from_fn(|k| v_cur[ec.nodes[k]]);
                let mut t_aa = 0.0;
                let mut t_av = 0.0;
                let mut t_vv = 0.0;
                for m in 0..6 {
                    for n in 0..6 {
                        t_aa += da[m] * ec.mass[m][n] * da[n];
                    }
                    for k in 0..4 {
                        t_av += da[m] * ec.c_av[m][k] * ve[k];
                    }
                }
                for k in 0..4 {
                    for l in 0..4 {
                        t_vv += ve[k] * ec.k_vv[k][l] * ve[l];
                    }
                }
                p_e = ec.sigma * (t_aa + 2.0 * t_av + t_vv);
            }
            total_eddy_loss += p_e;
            elem_loss_density.push(p_e / ec.vol);
            elem_b.push(b);
            elem_h.push(h);
            elem_je.push(je);
        }

        let mut flux_linkages = Vec::with_capacity(n_coils);
        let mut voltages = Vec::with_capacity(n_coils);
        let mut copper_losses = Vec::with_capacity(n_coils);
        let mut max_voltage_residual = 0.0_f64;
        for w in 0..n_coils {
            let phi_new: f64 = c_full[w].iter().zip(a_cur.iter()).map(|(c, a)| c * a).sum();
            let iw = i_sol[w];
            let v_kvl =
                r_vec[w] * iw + l_end_vec[w] * (iw - i_prev[w]) * inv_dt + (phi_new - phi_prev[w]) * inv_dt;
            match excitations[w] {
                EdgeCoilExcitation::Voltage(vv) => {
                    max_voltage_residual = max_voltage_residual.max((v_kvl - vv).abs());
                    voltages.push(vv);
                }
                EdgeCoilExcitation::Current(_) => {
                    voltages.push(v_kvl);
                }
            }
            flux_linkages.push(phi_new);
            copper_losses.push(r_vec[w] * iw * iw);
        }

        *time += cfg.dt;
        *a_prev = a_cur.clone();
        *v_prev = v_cur.clone();
        *i_prev = i_sol.clone();

        let state = EdgeTransientState {
            time: *time,
            a_edge: a_cur,
            v_node: v_cur,
            elem_b,
            elem_h,
            elem_je,
            elem_loss_density,
            total_eddy_loss,
            energy,
            max_b,
            newton_iters: iters_done,
        };
        Ok(EdgeTransientStep {
            state,
            currents: i_sol,
            voltages,
            flux_linkages,
            copper_losses,
            eddy_loss_w: total_eddy_loss,
            max_voltage_residual,
        })
    }
}

// ==============================================================================
// 3b. 3D Inductance & Multi-Conductor R_DC/L_DC/R_AC(f)/L_AC(f) Extraction
// ==============================================================================

/// Computes the purely magnetic 3D inductance matrix $L_{ij} = \mathbf{c}_i^T \mathbf{K}_t^{-1} \mathbf{c}_j$ [H]
/// (without external `l_end`) for stranded windings with coupling vectors `winding_f_units`.
///
/// When `a_op` is `Some(a_edge)` and `incremental` is `true`, uses the consistent differential
/// reluctivity tensor $\nu\mathbf{I} + 2\nu'\mathbf{B}\mathbf{B}^T$ evaluated at `a_edge`;
/// otherwise uses the secant (or initial linear) reluctivity.
pub fn extract_edge_inductance_matrix(
    mesh: &Mesh,
    edge_mesh: &EdgeMesh,
    materials: &[MagMaterial],
    regions: &[EdgeRegionSpec],
    gauge: EdgeGauge,
    dirichlet_a: &[EdgeDirichletBc],
    winding_f_units: &[Option<&[f64]>],
    a_op: Option<&[f64]>,
    incremental: bool,
) -> Result<Vec<Vec<f64>>, String> {
    let nw = winding_f_units.len();
    if nw == 0 {
        return Ok(Vec::new());
    }
    let caches = build_elem_caches(mesh, edge_mesh, materials, regions, None)?;
    let (free_map, _a_dir, n_free, _tree) = edge_free_map_static(edge_mesh, gauge, dirichlet_a)?;
    if n_free == 0 {
        return Ok(vec![vec![0.0; nw]; nw]);
    }
    let eps_reg = match gauge {
        EdgeGauge::TreeCotree => 0.0,
        EdgeGauge::Regularized { eps_rel } | EdgeGauge::TreeCotreePlusReg { eps_rel } => eps_rel.max(0.0),
    };
    let l_dom = mesh_domain_diag(mesh);
    let l_dom2 = l_dom * l_dom;
    let n_edges = edge_mesh.n_edges();

    let mut trips = Vec::with_capacity(caches.len() * 36);
    for ec in &caches {
        let mat = &materials[ec.mat_idx];
        let reg_coef = elem_reg_coef(ec, eps_reg, l_dom2);
        let mut b = [0.0; 3];
        if let Some(a_vec) = a_op {
            for m in 0..6 {
                b = add3(b, scale3(ec.curls[m], a_vec[ec.edges[m]]));
            }
        }
        let b2 = dot3(b, b);
        let (nu, dnu, _) = eval_mat_nu(mat, b2);
        let dnu_eff = if incremental && a_op.is_some() {
            let dh_db = nu + 2.0 * b2 * dnu;
            if dh_db < 0.05 * nu { (0.05 * nu - nu) / (2.0 * b2.max(1e-30)) } else { dnu }
        } else {
            0.0
        };
        let d_nu = [
            [nu + 2.0 * dnu_eff * b[0] * b[0], 2.0 * dnu_eff * b[0] * b[1], 2.0 * dnu_eff * b[0] * b[2]],
            [2.0 * dnu_eff * b[1] * b[0], nu + 2.0 * dnu_eff * b[1] * b[1], 2.0 * dnu_eff * b[1] * b[2]],
            [2.0 * dnu_eff * b[2] * b[0], 2.0 * dnu_eff * b[2] * b[1], nu + 2.0 * dnu_eff * b[2] * b[2]],
        ];
        for m in 0..6 {
            let Some(dm) = free_map[ec.edges[m]] else { continue };
            let cm = ec.curls[m];
            let dcm = [
                d_nu[0][0] * cm[0] + d_nu[0][1] * cm[1] + d_nu[0][2] * cm[2],
                d_nu[1][0] * cm[0] + d_nu[1][1] * cm[1] + d_nu[1][2] * cm[2],
                d_nu[2][0] * cm[0] + d_nu[2][1] * cm[1] + d_nu[2][2] * cm[2],
            ];
            for n in m..6 {
                if let Some(dn) = free_map[ec.edges[n]] {
                    let val = ec.vol * dot3(dcm, ec.curls[n]) + reg_coef * ec.mass[m][n];
                    trips.push(Triplet::new(dm, dn, val));
                    if m != n {
                        trips.push(Triplet::new(dn, dm, val));
                    }
                }
            }
        }
    }

    let mut sparse_cache = EdgeRealSparseCache::default();
    let cache_key = 0x1d0c_7a4c_u64;
    let mut factored = false;
    let mut a_cols: Vec<Vec<f64>> = vec![Vec::new(); nw];
    let mut c_free: Vec<Vec<f64>> = vec![Vec::new(); nw];

    for j in 0..nw {
        let Some(fj) = winding_f_units[j] else { continue };
        if fj.len() != n_edges {
            return Err(format!("winding {j} coupling vector len {} != n_edges {n_edges}", fj.len()));
        }
        let mut rhs = vec![0.0; n_free];
        for (ei, fm) in free_map.iter().enumerate() {
            if let Some(d) = *fm {
                rhs[d] = fj[ei];
            }
        }
        let sol = if factored {
            sparse_cache
                .solve_cached_numeric_only(n_free, cache_key, &rhs)
                .ok_or_else(|| "inductance backsolve missing cached factor".to_string())?
        } else {
            factored = true;
            solve_real_spd_or_lu_cached(n_free, &trips, &rhs, &mut sparse_cache, Some(cache_key))?
        };
        c_free[j] = rhs;
        a_cols[j] = sol;
    }

    let mut lmat = vec![vec![0.0; nw]; nw];
    for i in 0..nw {
        if c_free[i].is_empty() {
            continue;
        }
        for j in i..nw {
            if a_cols[j].is_empty() {
                continue;
            }
            let lij: f64 = c_free[i].iter().zip(&a_cols[j]).map(|(c, a)| c * a).sum();
            lmat[i][j] = lij;
            lmat[j][i] = lij;
        }
    }
    Ok(lmat)
}

/// Definition of one 3D conductor port for multi-conductor impedance matrix extraction
/// ($R_{\text{DC}}, L_{\text{DC}}, R_{\text{AC}}(f), L_{\text{AC}}(f), \mathbf{Z}(f)$).
///
/// Two excitation modes are supported (all ports in a single extraction call must use the same mode):
/// * **Terminal-driven solid conductor** (non-empty `inlet_nodes` and `outlet_nodes`):
///   applies equipotential Dirichlet voltages ($V_j = 1$ V on `inlet_nodes`, $0$ V on `outlet_nodes`
///   and all other ports), extracts admittance $\mathbf{Y}(\omega)$, and inverts
///   $\mathbf{Z}(\omega) = \mathbf{Y}(\omega)^{-1}$ — capturing exact skin effect, proximity effect,
///   and shared ground-return planes. Open terminal planes carrying normal current require essential
///   `EdgeDirichletBc` ($\mathbf{A}\times\mathbf{n} = 0$, enforcing $B_n = 0$ and $\mathbf{G}^T\mathbf{f}_{\text{free}} = 0$).
///   For uniform extruded conductors on `Tet4` meshes, keep the longitudinal slice step $\Delta z$
///   comparable to the transverse skin-depth spacing (scale a short slice to full length) to avoid
///   high-aspect-ratio Whitney-1-form damping of high-frequency skin effect.
/// * **Closed-loop / prescribed-current conductor** (`unit_js: Some(...)` with empty terminal lists):
///   applies unit solenoidal $\mathbf{j}_j$ with natural $\mathbf{J}_e \cdot \mathbf{n} = 0$ on
///   conductor walls and extracts $R_{ij} = \operatorname{Re}\int \sigma^{-1} \mathbf{J}_{\text{tot},i}^* \cdot \mathbf{J}_{\text{tot},j}\, d\Omega$
///   and $L_{ij} = \operatorname{Re}\int \nu \mathbf{B}_i^* \cdot \mathbf{B}_j\, d\Omega$.
#[derive(Clone, Debug)]
pub struct ConductorPort3d {
    pub name: String,
    /// Mesh region IDs belonging to this conductor (used to associate electrostatic nodes).
    pub region_ids: Vec<u32>,
    /// Positive-terminal node indices ($\Gamma_{k,+}$).
    pub inlet_nodes: Vec<u32>,
    /// Reference/return-terminal node indices ($\Gamma_{k,-}$).
    pub outlet_nodes: Vec<u32>,
    /// Optional unit-current element current density [A/m² per A] for closed-loop conductors.
    pub unit_js: Option<Vec<[f64; 3]>>,
}

/// Extracted multi-conductor 3D resistance, inductance, and complex impedance matrix at one frequency
/// (`freq_hz == 0.0` denotes DC).
///
/// Units (SI): `r_ohm` [Ω], `l_h` [H], `z_ohm` [Ω] (`Z = R + j ω L`).
/// For peak phasor currents $\mathbf{I}$, time-averaged loss is $P = \frac{1}{2}\mathbf{I}^H \mathbf{R} \mathbf{I}$
/// and time-averaged stored magnetic energy is $W_m = \frac{1}{4}\mathbf{I}^H \mathbf{L} \mathbf{I}$
/// (at DC: $P = \mathbf{I}^T \mathbf{R}_{\text{DC}} \mathbf{I}$, $W_m = \frac{1}{2}\mathbf{I}^T \mathbf{L}_{\text{DC}} \mathbf{I}$).
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeRlMatrix {
    pub freq_hz: f64,
    pub n_ports: usize,
    pub port_names: Vec<String>,
    pub r_ohm: Vec<Vec<f64>>,
    pub l_h: Vec<Vec<f64>>,
    pub z_ohm: Vec<Vec<Complex64>>,
}

/// Full DC + wideband AC multi-conductor 3D RL extraction result.
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeRlSweepResult {
    pub dc: EdgeRlMatrix,
    pub ac: Vec<EdgeRlMatrix>,
}

fn validate_rl_ports(
    n_nodes: usize,
    n_elems: usize,
    caches: &[EdgeElemCache],
    ports: &[ConductorPort3d],
) -> Result<bool, String> {
    if ports.is_empty() {
        return Err("extract_3d_rl requires at least one ConductorPort3d".into());
    }
    let mut is_cond_node = vec![false; n_nodes];
    for ec in caches {
        if ec.sigma > 0.0 {
            for &ni in &ec.nodes {
                is_cond_node[ni] = true;
            }
        }
    }
    let first_has_terms = !ports[0].inlet_nodes.is_empty() || !ports[0].outlet_nodes.is_empty();
    for (p, port) in ports.iter().enumerate() {
        let has_terms = !port.inlet_nodes.is_empty() || !port.outlet_nodes.is_empty();
        if has_terms != first_has_terms {
            return Err(format!(
                "port {p} ('{}') mixes terminal-driven and unit_js modes; all ports must use the same mode",
                port.name
            ));
        }
        if has_terms {
            if port.inlet_nodes.is_empty() || port.outlet_nodes.is_empty() {
                return Err(format!(
                    "port {p} ('{}') requires non-empty inlet_nodes and outlet_nodes",
                    port.name
                ));
            }
            let mut in_cond = false;
            for &nd in &port.inlet_nodes {
                let i = nd as usize;
                if i >= n_nodes {
                    return Err(format!("port {p} inlet node {i} out of bounds ({n_nodes})"));
                }
                if is_cond_node[i] {
                    in_cond = true;
                }
            }
            let mut out_cond = false;
            for &nd in &port.outlet_nodes {
                let i = nd as usize;
                if i >= n_nodes {
                    return Err(format!("port {p} outlet node {i} out of bounds ({n_nodes})"));
                }
                if is_cond_node[i] {
                    out_cond = true;
                }
            }
            if !in_cond || !out_cond {
                return Err(format!(
                    "port {p} ('{}') terminal nodes must touch conducting elements (sigma > 0)",
                    port.name
                ));
            }
        } else {
            let Some(js) = port.unit_js.as_ref() else {
                return Err(format!(
                    "port {p} ('{}') must provide either (inlet_nodes, outlet_nodes) or unit_js",
                    port.name
                ));
            };
            if js.len() != n_elems {
                return Err(format!(
                    "port {p} ('{}') unit_js length {} does not match element count {n_elems}",
                    port.name,
                    js.len()
                ));
            }
        }
    }
    Ok(first_has_terms)
}

/// Solves DC multi-conductor resistance $R_{\text{DC}}$ and inductance $L_{\text{DC}}$ matrices.
fn extract_3d_rl_dc(
    mesh: &Mesh,
    edge_mesh: &EdgeMesh,
    materials: &[MagMaterial],
    regions: &[EdgeRegionSpec],
    gauge: EdgeGauge,
    dirichlet_a: &[EdgeDirichletBc],
    ports: &[ConductorPort3d],
    caches: &[EdgeElemCache],
    terminal_mode: bool,
) -> Result<EdgeRlMatrix, String> {
    let n_nodes = mesh.nodes.len();
    let n_elems = mesh.elems.len();
    let n_ports = ports.len();
    let port_names: Vec<String> = ports.iter().map(|p| p.name.clone()).collect();

    if terminal_mode {
        // Conductive nodes & fixed terminal node assignment (allow shared outlets at V = 0).
        let mut is_cond_node = vec![false; n_nodes];
        let mut cond_elems = Vec::new();
        for (ei, ec) in caches.iter().enumerate() {
            if ec.sigma > 0.0 {
                cond_elems.push(ei);
                for &ni in &ec.nodes {
                    is_cond_node[ni] = true;
                }
            }
        }
        let mut is_fixed = vec![false; n_nodes];
        let mut inlet_owner: HashMap<usize, usize> = HashMap::new();
        for (p, port) in ports.iter().enumerate() {
            for &nd in &port.inlet_nodes {
                let i = nd as usize;
                if is_cond_node[i] {
                    if let Some(&prev) = inlet_owner.get(&i)
                        && prev != p
                    {
                        return Err(format!("node {i} appears in inlet_nodes of both port {prev} and port {p}"));
                    }
                    inlet_owner.insert(i, p);
                    is_fixed[i] = true;
                }
            }
            for &nd in &port.outlet_nodes {
                let i = nd as usize;
                if is_cond_node[i] {
                    if inlet_owner.contains_key(&i) {
                        return Err(format!("node {i} appears in both inlet_nodes and outlet_nodes"));
                    }
                    is_fixed[i] = true;
                }
            }
        }

        // Ground one node on any unpinned floating conducting island.
        let mut dsu = crate::dsu::Dsu::new(n_nodes);
        for &ei in &cond_elems {
            let ec = &caches[ei];
            for &ni in &ec.nodes[1..] {
                dsu.union(ni, ec.nodes[0]);
            }
        }
        let mut has_pin: BTreeMap<usize, bool> = BTreeMap::new();
        let mut rep: BTreeMap<usize, usize> = BTreeMap::new();
        for i in 0..n_nodes {
            if !is_cond_node[i] {
                continue;
            }
            let r = dsu.find(i);
            rep.entry(r).or_insert(i);
            let e = has_pin.entry(r).or_insert(false);
            if is_fixed[i] {
                *e = true;
            }
        }
        for (r, pinned) in has_pin {
            if !pinned {
                is_fixed[rep[&r]] = true;
            }
        }

        let mut free_map = vec![None; n_nodes];
        let mut n_free = 0usize;
        for i in 0..n_nodes {
            if is_cond_node[i] && !is_fixed[i] {
                free_map[i] = Some(n_free);
                n_free += 1;
            }
        }

        let mut trips = Vec::with_capacity(cond_elems.len() * 16);
        for &ei in &cond_elems {
            let ec = &caches[ei];
            for k in 0..4 {
                if let Some(dk) = free_map[ec.nodes[k]] {
                    for l in 0..4 {
                        if let Some(dl) = free_map[ec.nodes[l]] {
                            trips.push(Triplet::new(dk, dl, ec.sigma * ec.k_vv[k][l]));
                        }
                    }
                }
            }
        }

        let mut dc_cache = EdgeRealSparseCache::default();
        let dc_key = 0xdc01_0001_u64;
        let mut factored = false;
        let mut phi_cols: Vec<Vec<f64>> = Vec::with_capacity(n_ports);
        for j in 0..n_ports {
            let mut phi = vec![0.0; n_nodes];
            for &nd in &ports[j].inlet_nodes {
                let i = nd as usize;
                if is_cond_node[i] {
                    phi[i] = 1.0;
                }
            }
            if n_free > 0 {
                let mut rhs = vec![0.0; n_free];
                for &ei in &cond_elems {
                    let ec = &caches[ei];
                    for k in 0..4 {
                        if let Some(dk) = free_map[ec.nodes[k]] {
                            for l in 0..4 {
                                let nl = ec.nodes[l];
                                if is_fixed[nl] && phi[nl] != 0.0 {
                                    rhs[dk] -= ec.sigma * ec.k_vv[k][l] * phi[nl];
                                }
                            }
                        }
                    }
                }
                let sol = if factored {
                    dc_cache
                        .solve_cached_numeric_only(n_free, dc_key, &rhs)
                        .ok_or_else(|| "DC conduction backsolve missing factor".to_string())?
                } else {
                    factored = true;
                    solve_real_spd_or_lu_cached(n_free, &trips, &rhs, &mut dc_cache, Some(dc_key))?
                };
                for (i, fm) in free_map.iter().enumerate() {
                    if let Some(d) = *fm {
                        phi[i] = sol[d];
                    }
                }
            }
            phi_cols.push(phi);
        }

        // Exact weak-form conductance matrix G_ij = sum_{k in inlet_i} (K_sigma phi_j)_k
        let mut g_mat = vec![0.0; n_ports * n_ports];
        for j in 0..n_ports {
            let phi_j = &phi_cols[j];
            for &ei in &cond_elems {
                let ec = &caches[ei];
                for k in 0..4 {
                    let nk = ec.nodes[k];
                    if let Some(&pi) = inlet_owner.get(&nk) {
                        let mut acc = 0.0;
                        for l in 0..4 {
                            acc += ec.k_vv[k][l] * phi_j[ec.nodes[l]];
                        }
                        g_mat[pi * n_ports + j] += ec.sigma * acc;
                    }
                }
            }
        }
        // Symmetrize G_DC and invert R_DC = G_DC^{-1}
        for i in 0..n_ports {
            for j in (i + 1)..n_ports {
                let avg = 0.5 * (g_mat[i * n_ports + j] + g_mat[j * n_ports + i]);
                g_mat[i * n_ports + j] = avg;
                g_mat[j * n_ports + i] = avg;
            }
        }
        let mut r_ohm = vec![vec![0.0; n_ports]; n_ports];
        for j in 0..n_ports {
            let mut e_j = vec![0.0; n_ports];
            e_j[j] = 1.0;
            let col = crate::math::solve_dense_real(&g_mat, &e_j, n_ports)
                .ok_or_else(|| "DC conductance matrix G_DC is singular (check conductor continuity and terminals)".to_string())?;
            for i in 0..n_ports {
                r_ohm[i][j] = col[i];
            }
        }
        for i in 0..n_ports {
            for j in (i + 1)..n_ports {
                let avg = 0.5 * (r_ohm[i][j] + r_ohm[j][i]);
                r_ohm[i][j] = avg;
                r_ohm[j][i] = avg;
            }
        }

        // Unit-current DC current densities: J_j = sum_k R_{DC,kj} * (-sigma grad phi_k)
        let mut f_units: Vec<Vec<f64>> = Vec::with_capacity(n_ports);
        for j in 0..n_ports {
            let mut unit_js = vec![[0.0; 3]; n_elems];
            for &ei in &cond_elems {
                let ec = &caches[ei];
                let mut grad_p = [0.0; 3];
                for k in 0..n_ports {
                    let r_kj = r_ohm[k][j];
                    if r_kj == 0.0 {
                        continue;
                    }
                    let phi_k = &phi_cols[k];
                    for a in 0..4 {
                        grad_p = add3(grad_p, scale3(ec.grad[a], r_kj * phi_k[ec.nodes[a]]));
                    }
                }
                unit_js[ei] = scale3(grad_p, -ec.sigma);
            }
            f_units.push(edge_unit_load_vector(mesh, edge_mesh, &unit_js)?);
        }
        // Verify discrete solenoidal compatibility G^T f_free = 0 (Fredholm alternative for
        // curl(nu curl A) = J). Leaving terminal faces free of A x n = 0 violates div(J) = 0 on
        // free terminal nodes, making K_curl a = f inconsistent and gauge-dependent.
        let mut dir_node = vec![false; n_nodes];
        for bc in dirichlet_a {
            if bc.edge < edge_mesh.edges.len() {
                let [u, v] = edge_mesh.edges[bc.edge];
                dir_node[u as usize] = true;
                dir_node[v as usize] = true;
            }
        }
        for (p, fj) in f_units.iter().enumerate() {
            let f_max = fj.iter().fold(0.0_f64, |m, &v| m.max(v.abs()));
            if f_max <= 0.0 {
                continue;
            }
            let gtf = edge_mesh.discrete_div_transpose(fj);
            let mut gtf_max = 0.0_f64;
            for i in 0..n_nodes {
                if !dir_node[i] {
                    gtf_max = gtf_max.max(gtf[i].abs());
                }
            }
            if gtf_max > 1e-6 * f_max {
                return Err(format!(
                    "extract_3d_rl_dc: port {p} ('{}') load is not discretely divergence-free on free nodes \
                     (||G^T f_free||_inf = {gtf_max:.3e}, ||f||_inf = {f_max:.3e}); apply EdgeDirichletBc \
                     (A x n = 0, i.e. B_n = 0) on all terminal planes carrying normal current",
                    ports[p].name
                ));
            }
        }
        let f_refs: Vec<Option<&[f64]>> = f_units.iter().map(|v| Some(v.as_slice())).collect();
        let l_h = extract_edge_inductance_matrix(
            mesh,
            edge_mesh,
            materials,
            regions,
            gauge,
            dirichlet_a,
            &f_refs,
            None,
            false,
        )?;
        let z_ohm: Vec<Vec<Complex64>> =
            r_ohm.iter().map(|row| row.iter().map(|&r| Complex64::new(r, 0.0)).collect()).collect();
        Ok(EdgeRlMatrix { freq_hz: 0.0, n_ports, port_names, r_ohm, l_h, z_ohm })
    } else {
        // Closed-loop / prescribed unit_js mode.
        let mut r_ohm = vec![vec![0.0; n_ports]; n_ports];
        let mut f_units = Vec::with_capacity(n_ports);
        for j in 0..n_ports {
            let js_j = ports[j].unit_js.as_ref().unwrap();
            f_units.push(edge_unit_load_vector(mesh, edge_mesh, js_j)?);
            for i in j..n_ports {
                let js_i = ports[i].unit_js.as_ref().unwrap();
                let mut acc = 0.0;
                for (ei, ec) in caches.iter().enumerate() {
                    let ji = js_i[ei];
                    let jj = js_j[ei];
                    let d = dot3(ji, jj);
                    if d == 0.0 {
                        continue;
                    }
                    if ec.sigma <= 0.0 {
                        return Err(format!(
                            "port '{}' carries nonzero unit_js in non-conducting element {ei} (sigma = 0)",
                            ports[i].name
                        ));
                    }
                    acc += (ec.vol / ec.sigma) * d;
                }
                r_ohm[i][j] = acc;
                r_ohm[j][i] = acc;
            }
        }
        let f_refs: Vec<Option<&[f64]>> = f_units.iter().map(|v| Some(v.as_slice())).collect();
        let l_h = extract_edge_inductance_matrix(
            mesh,
            edge_mesh,
            materials,
            regions,
            gauge,
            dirichlet_a,
            &f_refs,
            None,
            false,
        )?;
        let z_ohm: Vec<Vec<Complex64>> =
            r_ohm.iter().map(|row| row.iter().map(|&r| Complex64::new(r, 0.0)).collect()).collect();
        Ok(EdgeRlMatrix { freq_hz: 0.0, n_ports, port_names, r_ohm, l_h, z_ohm })
    }
}

/// Extracts the 3D multi-conductor impedance matrix $\mathbf{Z}(f) = \mathbf{R}(f) + j\omega\mathbf{L}(f)$
/// at a single frequency `freq_hz` (`freq_hz <= 0.0` computes exact DC `R_DC`, `L_DC`).
#[allow(clippy::too_many_arguments)]
pub fn extract_3d_rl_matrix(
    mesh: &Mesh,
    edge_mesh: &EdgeMesh,
    materials: &[MagMaterial],
    regions: &[EdgeRegionSpec],
    gauge: EdgeGauge,
    dirichlet_a: &[EdgeDirichletBc],
    ports: &[ConductorPort3d],
    freq_hz: f64,
) -> Result<EdgeRlMatrix, String> {
    if freq_hz <= 0.0 {
        let caches = build_elem_caches(mesh, edge_mesh, materials, regions, None)?;
        let terminal_mode = validate_rl_ports(mesh.nodes.len(), mesh.elems.len(), &caches, ports)?;
        extract_3d_rl_dc(mesh, edge_mesh, materials, regions, gauge, dirichlet_a, ports, &caches, terminal_mode)
    } else {
        let res = extract_3d_rl_sweep(mesh, edge_mesh, materials, regions, gauge, dirichlet_a, ports, &[freq_hz])?;
        Ok(res.ac.into_iter().next().unwrap())
    }
}

/// Extracts DC (`R_DC`, `L_DC`) and wideband AC (`R_AC(f)`, `L_AC(f)`, `Z(f)`) multi-conductor
/// impedance matrices in one call, reusing element operators, spanning-tree gauge, CSC pattern,
/// affine `(K_real, M_imag)` arrays, and symbolic complex LU ordering across all frequencies.
#[allow(clippy::too_many_arguments)]
pub fn extract_3d_rl_sweep(
    mesh: &Mesh,
    edge_mesh: &EdgeMesh,
    materials: &[MagMaterial],
    regions: &[EdgeRegionSpec],
    gauge: EdgeGauge,
    dirichlet_a: &[EdgeDirichletBc],
    ports: &[ConductorPort3d],
    freqs_hz: &[f64],
) -> Result<EdgeRlSweepResult, String> {
    let caches = build_elem_caches(mesh, edge_mesh, materials, regions, None)?;
    let n_nodes = mesh.nodes.len();
    let n_elems = mesh.elems.len();
    let n_ports = ports.len();
    let port_names: Vec<String> = ports.iter().map(|p| p.name.clone()).collect();
    let terminal_mode = validate_rl_ports(n_nodes, n_elems, &caches, ports)?;

    let dc = extract_3d_rl_dc(mesh, edge_mesh, materials, regions, gauge, dirichlet_a, ports, &caches, terminal_mode)?;
    if freqs_hz.is_empty() {
        return Ok(EdgeRlSweepResult { dc, ac: Vec::new() });
    }
    for &f in freqs_hz {
        if !(f > 0.0) || !f.is_finite() {
            return Err(format!("AC sweep frequency must be finite and positive, got {f} Hz"));
        }
    }

    let dir_a_c: Vec<EdgeDirichletComplexBc> = dirichlet_a
        .iter()
        .map(|bc| EdgeDirichletComplexBc { edge: bc.edge, value: Complex64::new(bc.value, 0.0) })
        .collect();

    if terminal_mode {
        // Build shared voltage-terminal Dirichlet topology: all inlet and outlet nodes are fixed;
        // column j sets V = 1 V on port j's inlet nodes and 0 V on all other fixed nodes.
        let mut is_cond_node = vec![false; n_nodes];
        let mut cond_elems = Vec::new();
        for (ei, ec) in caches.iter().enumerate() {
            if ec.sigma > 0.0 {
                cond_elems.push(ei);
                for &ni in &ec.nodes {
                    is_cond_node[ni] = true;
                }
            }
        }
        let mut inlet_owner: HashMap<usize, usize> = HashMap::new();
        let mut dirichlet_v: Vec<VoltageDirichletComplexBc> = Vec::new();
        let mut seen_v = vec![false; n_nodes];
        for (p, port) in ports.iter().enumerate() {
            for &nd in &port.inlet_nodes {
                let i = nd as usize;
                if is_cond_node[i] {
                    inlet_owner.insert(i, p);
                    if !seen_v[i] {
                        seen_v[i] = true;
                        dirichlet_v.push(VoltageDirichletComplexBc { node: nd, value: Complex64::new(0.0, 0.0) });
                    }
                }
            }
            for &nd in &port.outlet_nodes {
                let i = nd as usize;
                if is_cond_node[i] && !seen_v[i] {
                    seen_v[i] = true;
                    dirichlet_v.push(VoltageDirichletComplexBc { node: nd, value: Complex64::new(0.0, 0.0) });
                }
            }
        }

        let mut base_cfg = EdgeHarmonicConfig::new(freqs_hz[0], regions);
        base_cfg.gauge = gauge;
        base_cfg.dirichlet_a = &dir_a_c;
        base_cfg.dirichlet_v = &dirichlet_v;
        base_cfg.ground_unpinned_conductors = true;
        let prep = EdgeHarmonicPrepared::build(mesh, edge_mesh, materials, &base_cfg, 0)?;

        // Precompute column RHS vectors for V_j = 1 V on port j's inlet nodes (0 V on all other fixed V).
        let n_tot = prep.n_tot;
        let n_a_free = prep.n_a_free;
        let mut rhs_cols: Vec<Vec<Complex64>> = vec![vec![Complex64::new(0.0, 0.0); n_tot]; n_ports];
        for &ei in &cond_elems {
            let ec = &prep.caches[ei];
            let sig = ec.sigma;
            for l in 0..4 {
                let nl = ec.nodes[l];
                let Some(&pj) = inlet_owner.get(&nl) else { continue };
                let rhs_j = &mut rhs_cols[pj];
                for m in 0..6 {
                    if let Some(am) = prep.a_free_map[ec.edges[m]] {
                        rhs_j[am] -= Complex64::new(sig * ec.c_av[m][l], 0.0);
                    }
                }
                for k in 0..4 {
                    if let Some(vk) = prep.v_free_map[ec.nodes[k]] {
                        rhs_j[n_a_free + vk] -= Complex64::new(sig * ec.k_vv[k][l], 0.0);
                    }
                }
            }
        }

        let par = if n_tot > 0 { crate::exec::faer_par_for(n_tot, prep.k_real.len()) } else { faer::Par::Seq };
        let mut numeric = faer::sparse::linalg::lu::NumericLu::new();
        let (mut fac_buf, mut sol_buf) = if let Some(sym_lu) = prep.sym_lu.as_ref() {
            let fac_req = sym_lu.factorize_numeric_lu_scratch::<Complex64>(par, Default::default());
            let sol_req = sym_lu.solve_in_place_scratch::<Complex64>(1, par);
            (
                faer::dyn_stack::MemBuffer::try_new(fac_req)
                    .map_err(|_| "RL sweep LU scratch allocation failed".to_string())?,
                faer::dyn_stack::MemBuffer::try_new(sol_req)
                    .map_err(|_| "RL sweep solve scratch allocation failed".to_string())?,
            )
        } else {
            (
                faer::dyn_stack::MemBuffer::new(faer::dyn_stack::StackReq::EMPTY),
                faer::dyn_stack::MemBuffer::new(faer::dyn_stack::StackReq::EMPTY),
            )
        };
        let mut vals = vec![Complex64::new(0.0, 0.0); prep.k_real.len()];
        let mut rhs_buf = vec![Complex64::new(0.0, 0.0); n_tot];
        let mut ac = Vec::with_capacity(freqs_hz.len());

        for &f_hz in freqs_hz {
            let omega = 2.0 * std::f64::consts::PI * f_hz;
            let jw = Complex64::new(0.0, omega);
            if n_tot > 0 {
                for ((v, &kr), &mi) in vals.iter_mut().zip(prep.k_real.iter()).zip(prep.m_imag.iter()) {
                    *v = Complex64::new(kr, omega * mi);
                }
                let sym_csc = prep.sym_csc.as_ref().unwrap();
                let sym_lu = prep.sym_lu.as_ref().unwrap();
                let mat_ref = SparseColMatRef::new(sym_csc.as_ref(), &vals);
                sym_lu
                    .factorize_numeric_lu::<Complex64>(
                        &mut numeric,
                        mat_ref,
                        par,
                        faer::dyn_stack::MemStack::new(&mut fac_buf),
                        Default::default(),
                    )
                    .map_err(|e| format!("RL sweep harmonic LU failed at {f_hz} Hz: {e:?}"))?;
            }

            let mut y_mat = vec![Complex64::new(0.0, 0.0); n_ports * n_ports];
            for j in 0..n_ports {
                let mut a_edge = prep.a_dir.clone();
                let mut v_node = vec![Complex64::new(0.0, 0.0); n_nodes];
                for (&ni, &owner) in &inlet_owner {
                    if owner == j {
                        v_node[ni] = Complex64::new(1.0, 0.0);
                    }
                }
                if n_tot > 0 {
                    for i in 0..n_tot {
                        rhs_buf[i] = prep.rhs_dir_0[i] + rhs_cols[j][i] + prep.rhs_dir_1[i] * omega;
                    }
                    let sym_lu = prep.sym_lu.as_ref().unwrap();
                    faer::sparse::linalg::lu::LuRef::new_unchecked(sym_lu, &numeric).solve_in_place_with_conj(
                        faer::Conj::No,
                        MatMut::from_column_major_slice_mut(&mut rhs_buf, n_tot, 1),
                        par,
                        faer::dyn_stack::MemStack::new(&mut sol_buf),
                    );
                    for (ei, fm) in prep.a_free_map.iter().enumerate() {
                        if let Some(da) = *fm {
                            a_edge[ei] = rhs_buf[da];
                        }
                    }
                    for (ni, fm) in prep.v_free_map.iter().enumerate() {
                        if let Some(dv) = *fm {
                            v_node[ni] = jw * rhs_buf[n_a_free + dv];
                        }
                    }
                }

                // Weak-form admittance column: I_in,i = sum_{k in inlet_i} sigma (C_av^T (jw A) + K_vv V)_k
                for &ei in &cond_elems {
                    let ec = &prep.caches[ei];
                    let sig = ec.sigma;
                    for k in 0..4 {
                        let nk = ec.nodes[k];
                        let Some(&pi) = inlet_owner.get(&nk) else { continue };
                        let mut acc = Complex64::new(0.0, 0.0);
                        for m in 0..6 {
                            acc += (jw * a_edge[ec.edges[m]]) * ec.c_av[m][k];
                        }
                        for l in 0..4 {
                            acc += v_node[ec.nodes[l]] * ec.k_vv[k][l];
                        }
                        y_mat[pi * n_ports + j] += acc * sig;
                    }
                }
            }

            // Symmetrize reciprocal Y(omega) and invert Z(omega) = Y(omega)^{-1}.
            for i in 0..n_ports {
                for j in (i + 1)..n_ports {
                    let avg = (y_mat[i * n_ports + j] + y_mat[j * n_ports + i]) * 0.5;
                    y_mat[i * n_ports + j] = avg;
                    y_mat[j * n_ports + i] = avg;
                }
            }
            let mut z_ohm = vec![vec![Complex64::new(0.0, 0.0); n_ports]; n_ports];
            for j in 0..n_ports {
                let mut e_j = vec![Complex64::new(0.0, 0.0); n_ports];
                e_j[j] = Complex64::new(1.0, 0.0);
                let col = crate::math::solve_dense_complex_tol(&y_mat, &e_j, n_ports, 1e-18)
                    .map_err(|_| format!("admittance matrix Y({f_hz} Hz) is singular"))?;
                for i in 0..n_ports {
                    z_ohm[i][j] = col[i];
                }
            }
            let mut r_ohm = vec![vec![0.0; n_ports]; n_ports];
            let mut l_h = vec![vec![0.0; n_ports]; n_ports];
            for i in 0..n_ports {
                for j in i..n_ports {
                    let z_sym = (z_ohm[i][j] + z_ohm[j][i]) * 0.5;
                    z_ohm[i][j] = z_sym;
                    z_ohm[j][i] = z_sym;
                    r_ohm[i][j] = z_sym.re;
                    r_ohm[j][i] = z_sym.re;
                    l_h[i][j] = z_sym.im / omega;
                    l_h[j][i] = z_sym.im / omega;
                }
            }
            ac.push(EdgeRlMatrix { freq_hz: f_hz, n_ports, port_names: port_names.clone(), r_ohm, l_h, z_ohm });
        }

        Ok(EdgeRlSweepResult { dc, ac })
    } else {
        // Closed-loop / unit_js mode: J_s + free V (natural BC enforces zero net eddy current per conductor).
        let mut base_cfg = EdgeHarmonicConfig::new(freqs_hz[0], regions);
        base_cfg.gauge = gauge;
        base_cfg.dirichlet_a = &dir_a_c;
        base_cfg.ground_unpinned_conductors = true;
        let prep = EdgeHarmonicPrepared::build(mesh, edge_mesh, materials, &base_cfg, 0)?;

        let mut f_units = Vec::with_capacity(n_ports);
        for port in ports {
            f_units.push(edge_unit_load_vector(mesh, edge_mesh, port.unit_js.as_ref().unwrap())?);
        }

        let n_tot = prep.n_tot;
        let n_a_free = prep.n_a_free;
        let par = if n_tot > 0 { crate::exec::faer_par_for(n_tot, prep.k_real.len()) } else { faer::Par::Seq };
        let mut numeric = faer::sparse::linalg::lu::NumericLu::new();
        let (mut fac_buf, mut sol_buf) = if let Some(sym_lu) = prep.sym_lu.as_ref() {
            let fac_req = sym_lu.factorize_numeric_lu_scratch::<Complex64>(par, Default::default());
            let sol_req = sym_lu.solve_in_place_scratch::<Complex64>(1, par);
            (
                faer::dyn_stack::MemBuffer::try_new(fac_req)
                    .map_err(|_| "RL sweep LU scratch allocation failed".to_string())?,
                faer::dyn_stack::MemBuffer::try_new(sol_req)
                    .map_err(|_| "RL sweep solve scratch allocation failed".to_string())?,
            )
        } else {
            (
                faer::dyn_stack::MemBuffer::new(faer::dyn_stack::StackReq::EMPTY),
                faer::dyn_stack::MemBuffer::new(faer::dyn_stack::StackReq::EMPTY),
            )
        };
        let mut vals = vec![Complex64::new(0.0, 0.0); prep.k_real.len()];
        let mut rhs_buf = vec![Complex64::new(0.0, 0.0); n_tot];
        let mut ac = Vec::with_capacity(freqs_hz.len());

        for &f_hz in freqs_hz {
            let omega = 2.0 * std::f64::consts::PI * f_hz;
            let jw = Complex64::new(0.0, omega);
            if n_tot > 0 {
                for ((v, &kr), &mi) in vals.iter_mut().zip(prep.k_real.iter()).zip(prep.m_imag.iter()) {
                    *v = Complex64::new(kr, omega * mi);
                }
                let sym_csc = prep.sym_csc.as_ref().unwrap();
                let sym_lu = prep.sym_lu.as_ref().unwrap();
                let mat_ref = SparseColMatRef::new(sym_csc.as_ref(), &vals);
                sym_lu
                    .factorize_numeric_lu::<Complex64>(
                        &mut numeric,
                        mat_ref,
                        par,
                        faer::dyn_stack::MemStack::new(&mut fac_buf),
                        Default::default(),
                    )
                    .map_err(|e| format!("RL sweep harmonic LU failed at {f_hz} Hz: {e:?}"))?;
            }

            let mut a_cols: Vec<Vec<Complex64>> = Vec::with_capacity(n_ports);
            let mut v_cols: Vec<Vec<Complex64>> = Vec::with_capacity(n_ports);
            for j in 0..n_ports {
                let mut a_edge = prep.a_dir.clone();
                let mut v_node = prep.v_fixed_val.clone();
                if n_tot > 0 {
                    for i in 0..n_tot {
                        rhs_buf[i] = prep.rhs_dir_0[i] + prep.rhs_dir_1[i] * omega;
                    }
                    for (ei, fm) in prep.a_free_map.iter().enumerate() {
                        if let Some(da) = *fm {
                            rhs_buf[da] += Complex64::new(f_units[j][ei], 0.0);
                        }
                    }
                    let sym_lu = prep.sym_lu.as_ref().unwrap();
                    faer::sparse::linalg::lu::LuRef::new_unchecked(sym_lu, &numeric).solve_in_place_with_conj(
                        faer::Conj::No,
                        MatMut::from_column_major_slice_mut(&mut rhs_buf, n_tot, 1),
                        par,
                        faer::dyn_stack::MemStack::new(&mut sol_buf),
                    );
                    for (ei, fm) in prep.a_free_map.iter().enumerate() {
                        if let Some(da) = *fm {
                            a_edge[ei] = rhs_buf[da];
                        }
                    }
                    for (ni, fm) in prep.v_free_map.iter().enumerate() {
                        if let Some(dv) = *fm {
                            v_node[ni] = jw * rhs_buf[n_a_free + dv];
                        }
                    }
                }
                a_cols.push(a_edge);
                v_cols.push(v_node);
            }

            // Bilinear energy & Joule-power polarization:
            //   R_ij = Re(int_cond (1/sigma) J_tot,i^* . J_tot,j dV)   (J_tot = J_s - sigma(jw A + grad V))
            //   L_ij = Re(int_Omega nu B_i^* . B_j dV)
            let mut r_ohm = vec![vec![0.0; n_ports]; n_ports];
            let mut l_h = vec![vec![0.0; n_ports]; n_ports];
            for (ei, ec) in prep.caches.iter().enumerate() {
                let (nu_lin, _, _) = eval_mat_nu(&materials[ec.mat_idx], 0.0);
                let b_p: Vec<[Complex64; 3]> = (0..n_ports)
                    .map(|p| {
                        let mut b = [Complex64::new(0.0, 0.0); 3];
                        for m in 0..6 {
                            let am = a_cols[p][ec.edges[m]];
                            for d in 0..3 {
                                b[d] += am * ec.curls[m][d];
                            }
                        }
                        b
                    })
                    .collect();
                for i in 0..n_ports {
                    for j in i..n_ports {
                        let mut bb = 0.0;
                        for d in 0..3 {
                            bb += (b_p[i][d].conj() * b_p[j][d]).re;
                        }
                        l_h[i][j] += ec.vol * nu_lin * bb;
                    }
                }
                if ec.sigma > 0.0 {
                    let sig = ec.sigma;
                    let ea_p: Vec<[Complex64; 6]> =
                        (0..n_ports).map(|p| std::array::from_fn(|m| jw * a_cols[p][ec.edges[m]])).collect();
                    let ve_p: Vec<[Complex64; 4]> =
                        (0..n_ports).map(|p| std::array::from_fn(|k| v_cols[p][ec.nodes[k]])).collect();
                    let js_p: Vec<[f64; 3]> =
                        (0..n_ports).map(|p| ports[p].unit_js.as_ref().unwrap()[ei]).collect();
                    let fjs_p: Vec<[f64; 6]> = (0..n_ports)
                        .map(|p| {
                            let js = js_p[p];
                            std::array::from_fn(|m| {
                                let [ia, ib] = TET_EDGES[m];
                                ec.signs[m] * (ec.vol / 4.0) * dot3(js, sub3(ec.grad[ib], ec.grad[ia]))
                            })
                        })
                        .collect();
                    let gv_dot_p: Vec<[f64; 4]> = (0..n_ports)
                        .map(|p| {
                            let js = js_p[p];
                            std::array::from_fn(|k| ec.vol * dot3(js, ec.grad[k]))
                        })
                        .collect();
                    for i in 0..n_ports {
                        for j in i..n_ports {
                            let mut val = (ec.vol / sig) * dot3(js_p[i], js_p[j]);
                            let mut t_ij = 0.0;
                            for m in 0..6 {
                                t_ij -= fjs_p[i][m] * ea_p[j][m].re;
                                t_ij -= ea_p[i][m].re * fjs_p[j][m];
                                for n in 0..6 {
                                    t_ij += sig * (ea_p[i][m].conj() * ec.mass[m][n] * ea_p[j][n]).re;
                                }
                                for k in 0..4 {
                                    t_ij += sig * (ea_p[i][m].conj() * ec.c_av[m][k] * ve_p[j][k]).re;
                                    t_ij += sig * (ve_p[i][k].conj() * ec.c_av[m][k] * ea_p[j][m]).re;
                                }
                            }
                            for k in 0..4 {
                                t_ij -= gv_dot_p[i][k] * ve_p[j][k].re;
                                t_ij -= ve_p[i][k].re * gv_dot_p[j][k];
                                for l in 0..4 {
                                    t_ij += sig * (ve_p[i][k].conj() * ec.k_vv[k][l] * ve_p[j][l]).re;
                                }
                            }
                            val += t_ij;
                            r_ohm[i][j] += val;
                        }
                    }
                }
            }
            let mut z_ohm = vec![vec![Complex64::new(0.0, 0.0); n_ports]; n_ports];
            for i in 0..n_ports {
                for j in i..n_ports {
                    r_ohm[j][i] = r_ohm[i][j];
                    l_h[j][i] = l_h[i][j];
                    let z = Complex64::new(r_ohm[i][j], omega * l_h[i][j]);
                    z_ohm[i][j] = z;
                    z_ohm[j][i] = z;
                }
            }
            ac.push(EdgeRlMatrix { freq_hz: f_hz, n_ports, port_names: port_names.clone(), r_ohm, l_h, z_ohm });
        }
        Ok(EdgeRlSweepResult { dc, ac })
    }
}

// ==============================================================================
// 4. Recovery & Force Integration
// ==============================================================================

/// Volume-weighted recovery of constant element $\mathbf{B}$ onto `Tet4` mesh nodes [T].
pub fn recover_node_b_tet4(mesh: &Mesh, elem_b: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let n_nodes = mesh.nodes.len();
    let mut acc = vec![[0.0; 3]; n_nodes];
    let mut vol_sum = vec![0.0; n_nodes];
    for (ei, e) in mesh.elems.iter().enumerate() {
        if ei >= elem_b.len() || e.len() < 4 {
            continue;
        }
        let xe: [[f64; 3]; 4] = std::array::from_fn(|k| mesh.nodes[e[k] as usize]);
        let Ok((_, vol)) = tet4_grad_vol(xe) else {
            continue;
        };
        let w = 0.25 * vol;
        let b = elem_b[ei];
        for &nd in &e[..4] {
            let ni = nd as usize;
            acc[ni] = add3(acc[ni], scale3(b, w));
            vol_sum[ni] += w;
        }
    }
    (0..n_nodes).map(|i| if vol_sum[i] > 0.0 { scale3(acc[i], 1.0 / vol_sum[i]) } else { [0.0; 3] }).collect()
}

/// Volumetric Lorentz force $\int \mathbf{J}\times\mathbf{B}\,d\Omega$ [N] and torque
/// $\int (\mathbf{x}-\mathbf{x}_0)\times(\mathbf{J}\times\mathbf{B})\,d\Omega$ [N·m] over `target_regions`.
pub fn lorentz_force_and_torque(
    mesh: &Mesh,
    elem_j: &[[f64; 3]],
    elem_b: &[[f64; 3]],
    target_regions: &[u32],
    origin: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let target: HashSet<u32> = target_regions.iter().copied().collect();
    let mut f_tot = [0.0; 3];
    let mut t_tot = [0.0; 3];
    for (ei, e) in mesh.elems.iter().enumerate() {
        if !target.contains(&mesh.elem_region_of(ei)) || ei >= elem_j.len() || ei >= elem_b.len() || e.len() < 4 {
            continue;
        }
        let xe: [[f64; 3]; 4] = std::array::from_fn(|k| mesh.nodes[e[k] as usize]);
        let Ok((_, vol)) = tet4_grad_vol(xe) else {
            continue;
        };
        let cen = scale3(add3(add3(xe[0], xe[1]), add3(xe[2], xe[3])), 0.25);
        let df = scale3(cross3(elem_j[ei], elem_b[ei]), vol);
        f_tot = add3(f_tot, df);
        t_tot = add3(t_tot, cross3(sub3(cen, origin), df));
    }
    (f_tot, t_tot)
}

/// Maxwell Stress Tensor force [N] and torque [N·m] on `body_regions` across interface facets
/// shared with `air_regions` (evaluating $\mathbf{B}$ strictly in the air elements).
pub fn force_mst_edge(
    mesh: &Mesh,
    elem_b: &[[f64; 3]],
    body_regions: &[u32],
    air_regions: &[u32],
    origin: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let body_set: HashSet<u32> = body_regions.iter().copied().collect();
    let air_set: HashSet<u32> = air_regions.iter().copied().collect();
    let mut face_map: HashMap<[u32; 3], Vec<usize>> = HashMap::new();
    let faces = ElemShape::Tet4.faces();
    for (ei, e) in mesh.elems.iter().enumerate() {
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
    let mut f_tot = [0.0; 3];
    let mut t_tot = [0.0; 3];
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
        let p0 = mesh.nodes[tri[0] as usize];
        let p1 = mesh.nodes[tri[1] as usize];
        let p2 = mesh.nodes[tri[2] as usize];
        let mut n_area = scale3(cross3(sub3(p1, p0), sub3(p2, p0)), 0.5);
        if dot3(n_area, sub3(elem_cen(air_e), elem_cen(body_e))) < 0.0 {
            n_area = scale3(n_area, -1.0);
        }
        let df = mst_traction(elem_b[air_e], n_area);
        let fc = scale3(add3(add3(p0, p1), p2), 1.0 / 3.0);
        f_tot = add3(f_tot, df);
        t_tot = add3(t_tot, cross3(sub3(fc, origin), df));
    }
    (f_tot, t_tot)
}

/// Coulomb–Eggs virtual work force [N] and torque [N·m] on `body_regions` over adjacent `air_regions`
/// shell elements: $\mathbf{F} = -\int_{\Omega_{\text{shell}}} \mathbf{T}_M \cdot \nabla s\, d\Omega$.
pub fn force_virtual_work_edge(
    mesh: &Mesh,
    elem_b: &[[f64; 3]],
    body_regions: &[u32],
    air_regions: &[u32],
    origin: [f64; 3],
) -> ([f64; 3], [f64; 3]) {
    let body_set: HashSet<u32> = body_regions.iter().copied().collect();
    let air_set: HashSet<u32> = air_regions.iter().copied().collect();
    let mut body_nodes = vec![false; mesh.nodes.len()];
    for (ei, e) in mesh.elems.iter().enumerate() {
        if body_set.contains(&mesh.elem_region_of(ei)) {
            for &nd in &e[..4] {
                body_nodes[nd as usize] = true;
            }
        }
    }
    let mut f_tot = [0.0; 3];
    let mut t_tot = [0.0; 3];
    for (ei, e) in mesh.elems.iter().enumerate() {
        if !air_set.contains(&mesh.elem_region_of(ei)) || ei >= elem_b.len() {
            continue;
        }
        let s: [f64; 4] = std::array::from_fn(|k| if body_nodes[e[k] as usize] { 1.0 } else { 0.0 });
        let sum_s = s[0] + s[1] + s[2] + s[3];
        if sum_s == 0.0 || sum_s == 4.0 {
            continue;
        }
        let xe: [[f64; 3]; 4] = std::array::from_fn(|k| mesh.nodes[e[k] as usize]);
        let Ok((g, vol)) = tet4_grad_vol(xe) else {
            continue;
        };
        let mut grad_s = [0.0; 3];
        for k in 0..4 {
            grad_s = add3(grad_s, scale3(g[k], s[k]));
        }
        let df = scale3(mst_traction(elem_b[ei], grad_s), -vol);
        let cen = scale3(add3(add3(xe[0], xe[1]), add3(xe[2], xe[3])), 0.25);
        f_tot = add3(f_tot, df);
        t_tot = add3(t_tot, cross3(sub3(cen, origin), df));
    }
    (f_tot, t_tot)
}
