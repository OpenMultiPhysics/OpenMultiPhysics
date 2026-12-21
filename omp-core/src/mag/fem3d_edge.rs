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
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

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
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    dot3(a, a).sqrt()
}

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
        let mut parent: Vec<usize> = (0..n_nodes).collect();
        fn find(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                p[x] = p[p[x]];
                x = p[x];
            }
            x
        }
        for ec in caches {
            if ec.sigma > 0.0 {
                let r0 = find(&mut parent, ec.nodes[0]);
                for &ni in &ec.nodes[1..] {
                    let ri = find(&mut parent, ni);
                    if ri != r0 {
                        parent[ri] = r0;
                    }
                }
            }
        }
        let mut has_pin: HashMap<usize, bool> = HashMap::new();
        let mut rep: HashMap<usize, usize> = HashMap::new();
        for i in 0..n_nodes {
            if !is_cond_node[i] {
                continue;
            }
            let r = find(&mut parent, i);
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

/// Stateful Backward Euler transient 3D MQS solver with persistent element caches, spanning-tree
/// gauge, symbolic/numeric Cholesky/LU caching, and linear constant-dt fast path.
pub struct EdgeTransientSolver {
    pub time: f64,
    pub a_prev: Vec<f64>,
    pub v_prev: Vec<f64>,
    sparse_cache: EdgeRealSparseCache,
    prepared: Option<EdgeTransientPrepared>,
}

impl EdgeTransientSolver {
    pub fn new(n_edges: usize, n_nodes: usize) -> Self {
        Self {
            time: 0.0,
            a_prev: vec![0.0; n_edges],
            v_prev: vec![0.0; n_nodes],
            sparse_cache: EdgeRealSparseCache::default(),
            prepared: None,
        }
    }

    pub fn from_initial(time: f64, a_init: Vec<f64>, v_init: Vec<f64>) -> Self {
        Self { time, a_prev: a_init, v_prev: v_init, sparse_cache: EdgeRealSparseCache::default(), prepared: None }
    }

    /// Invalidates cached element operators, spanning-tree gauge, and sparse factorizations.
    pub fn invalidate(&mut self) {
        self.prepared = None;
        self.sparse_cache.invalidate();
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
            let mut parent: Vec<usize> = (0..n_nodes).collect();
            fn find(p: &mut [usize], mut x: usize) -> usize {
                while p[x] != x {
                    p[x] = p[p[x]];
                    x = p[x];
                }
                x
            }
            for &ei in &cond_elems {
                let ec = &caches[ei];
                let r0 = find(&mut parent, ec.nodes[0]);
                for &ni in &ec.nodes[1..] {
                    let ri = find(&mut parent, ni);
                    if ri != r0 {
                        parent[ri] = r0;
                    }
                }
            }
            let mut has_pin: HashMap<usize, bool> = HashMap::new();
            let mut rep: HashMap<usize, usize> = HashMap::new();
            for i in 0..n_nodes {
                if !is_cond_node[i] {
                    continue;
                }
                let r = find(&mut parent, i);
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
        let Self { time, a_prev, v_prev, sparse_cache, prepared } = self;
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
