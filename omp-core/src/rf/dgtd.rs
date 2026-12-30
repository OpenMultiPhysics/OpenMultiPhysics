//! 2D Nodal Discontinuous Galerkin Time-Domain (DG-TD) Maxwell solver on unstructured triangular
//! meshes (`SimplexMesh`) using Lagrange $P_1$ or $P_2$ nodal elements, exact Rankine–Hugoniot
//! upwind numerical fluxes across discontinuous $(\varepsilon_r, \mu_r)$ material interfaces,
//! and explicit 5-stage 4th-order low-storage Runge–Kutta (LSERK4) time integration.
//!
//! Supports both:
//! * **$\text{TM}_z$ polarization** (`Ez, Hx, Hy`):
//!   $$\varepsilon \partial_t E_z = \partial_x H_y - \partial_y H_x - \sigma E_z + J_z, \quad
//!     \mu \partial_t H_x = -\partial_y E_z, \quad
//!     \mu \partial_t H_y = +\partial_x E_z.$$
//! * **$\text{TE}_z$ polarization** (`Hz, Ex, Ey`):
//!   $$\mu \partial_t H_z = -(\partial_x E_y - \partial_y E_x), \quad
//!     \varepsilon \partial_t E_x = +\partial_y H_z - \sigma E_x, \quad
//!     \varepsilon \partial_t E_y = -\partial_x H_z - \sigma E_y.$$
//!
//! Because mass matrices are strictly block-diagonal per element and inverted once on the
//! reference triangle, each RK stage requires zero global linear solves and executes in parallel
//! across elements via `rayon`.
//!
//! # References
//! - J. S. Hesthaven & T. Warburton, *Nodal Discontinuous Galerkin Methods: Algorithms, Analysis,
//!   and Applications*, Springer, 2008, Ch. 3, 6 & 10.
//! - M. H. Carpenter & C. A. Kennedy, "Fourth-order $2N$-storage Runge–Kutta schemes",
//!   NASA Technical Memorandum 109112, 1994.
//! - D. M. Pozar, *Microwave Engineering*, 4th ed., Wiley, 2011, Ch. 1–2.

use super::materials::{C0, EPS0, ETA0, MU0, RfMaterial};
use crate::math::solve_dense_real;
use crate::pde::mesh::{SimplexMesh, TRI_EDGES, TRI_OPP};
use crate::pde::quad;
use crate::pde::space::lagrange_ref;
use num_complex::Complex64 as C64;
use rayon::prelude::*;
use std::collections::HashMap;
use std::f64::consts::PI;

/// Carpenter & Kennedy (1994) 5-stage, 4th-order $2N$-storage Runge–Kutta coefficients.
const RK4A: [f64; 5] = [
    0.0,
    -567_301_805_773.0 / 1_357_537_059_087.0,
    -2_404_267_990_393.0 / 2_016_746_695_238.0,
    -3_550_918_686_646.0 / 2_091_501_179_385.0,
    -1_275_806_237_668.0 / 842_570_457_699.0,
];
const RK4B: [f64; 5] = [
    1_432_997_174_477.0 / 9_575_080_441_755.0,
    5_161_836_677_717.0 / 13_612_068_292_357.0,
    1_720_146_321_549.0 / 2_090_206_949_498.0,
    3_134_564_353_537.0 / 4_481_467_310_338.0,
    2_277_821_191_437.0 / 14_882_151_754_819.0,
];
const RK4C: [f64; 5] = [
    0.0,
    1_432_997_174_477.0 / 9_575_080_441_755.0,
    2_526_269_341_429.0 / 6_820_363_962_896.0,
    2_006_345_519_317.0 / 3_224_310_063_776.0,
    2_802_321_613_138.0 / 2_924_317_926_251.0,
];

/// Polarization of the 2D DG-TD Maxwell system.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DgtdPolarization {
    /// $\text{TM}_z$ mode: field triple `(Ez, Hx, Hy)`.
    Tmz,
    /// $\text{TE}_z$ mode: field triple `(Hz, Ex, Ey)`.
    Tez,
}

/// Boundary condition applied to a tagged boundary facet of the 2D DG-TD mesh.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DgtdBc {
    /// Perfect Electric Conductor ($\hat{\mathbf{n}} \times \mathbf{E} = 0$).
    Pec,
    /// Perfect Magnetic Conductor ($\hat{\mathbf{n}} \times \mathbf{H} = 0$).
    Pmc,
    /// First-order Silver–Müller absorbing boundary condition (zero incoming characteristic).
    SilverMullerAbc,
    /// Resistive Leontovich Impedance Boundary Condition with sheet resistance $R_s$ [$\Omega$].
    Ibc { rs_ohm: f64 },
}

/// Time-domain isotropic electromagnetic material properties for one mesh region.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DgtdMaterial {
    pub eps_r: f64,
    pub mu_r: f64,
    /// Bulk electrical conductivity $\sigma$ [S/m].
    pub sigma_e: f64,
}

impl Default for DgtdMaterial {
    fn default() -> Self {
        Self { eps_r: 1.0, mu_r: 1.0, sigma_e: 0.0 }
    }
}

impl DgtdMaterial {
    pub fn vacuum() -> Self {
        Self::default()
    }

    pub fn dielectric(eps_r: f64, sigma_e: f64) -> Self {
        Self { eps_r: eps_r.max(1e-6), mu_r: 1.0, sigma_e: sigma_e.max(0.0) }
    }

    /// Evaluates an equivalent constant time-domain material from a dispersive [`RfMaterial`] at
    /// carrier frequency `freq_hz` and temperature `temp_k`.
    pub fn from_rf(mat: &RfMaterial, freq_hz: f64, temp_k: f64) -> Self {
        let omega = 2.0 * PI * freq_hz.max(1.0);
        let e = mat.eps_r_eff(freq_hz, temp_k);
        let m = mat.mu_r_eff(freq_hz);
        Self {
            eps_r: e.re.max(1e-6),
            mu_r: m.re.max(1e-6),
            sigma_e: (-omega * EPS0 * e.im).max(0.0),
        }
    }
}

/// Configuration for [`Dgtd2dSolver`].
#[derive(Clone, Debug)]
pub struct Dgtd2dConfig {
    /// Polynomial order of the nodal Lagrange basis (`1` = $P_1$, `2` = $P_2$).
    pub order: usize,
    /// Polarization (`Tmz` for `(Ez, Hx, Hy)` or `Tez` for `(Hz, Ex, Ey)`).
    pub polarization: DgtdPolarization,
    /// CFL safety number relative to the order-scaled inradius bound (default `0.5`).
    pub cfl: f64,
    /// Material properties indexed by `mesh.region[c]` (missing indices default to vacuum).
    pub region_materials: Vec<DgtdMaterial>,
    /// Boundary condition indexed by boundary facet tag (missing tags default to [`DgtdBc::Pec`]).
    pub bc_by_tag: Vec<DgtdBc>,
    /// `(x, y)` probe coordinates [m] sampled every time step.
    pub probes: Vec<[f64; 2]>,
    /// Save a full nodal snapshot every `snapshot_every` steps (`0` saves initial + final only).
    pub snapshot_every: usize,
    /// Optional fixed time-step override [s]; otherwise CFL-bounded `dt_cfl()` is used.
    pub fixed_dt: Option<f64>,
}

impl Default for Dgtd2dConfig {
    fn default() -> Self {
        Self {
            order: 2,
            polarization: DgtdPolarization::Tmz,
            cfl: 0.5,
            region_materials: vec![DgtdMaterial::vacuum()],
            bc_by_tag: vec![DgtdBc::Pec; 4],
            probes: Vec::new(),
            snapshot_every: 0,
            fixed_dt: None,
        }
    }
}

/// Full discontinuous nodal field snapshot at one instant in time.
#[derive(Clone, Debug)]
pub struct DgtdSnapshot {
    pub time_s: f64,
    /// First field component (`Ez` for TMz, `Hz` for TEz), layout `cell * np + local_node`.
    pub f0: Vec<f64>,
    /// Second field component (`Hx` for TMz, `Ex` for TEz).
    pub f1: Vec<f64>,
    /// Third field component (`Hy` for TMz, `Ey` for TEz).
    pub f2: Vec<f64>,
}

/// Output summary and time histories returned by [`Dgtd2dSolver::run`] and the built-in drivers.
#[derive(Clone, Debug)]
pub struct Dgtd2dResult {
    pub order: usize,
    pub polarization: DgtdPolarization,
    pub n_cells: usize,
    pub np_per_cell: usize,
    pub dt_s: f64,
    pub n_steps: usize,
    pub times_s: Vec<f64>,
    /// Total electromagnetic energy $W(t) = \frac{1}{2}\int (\varepsilon |\mathbf{E}|^2 + \mu |\mathbf{H}|^2)\,dA$ [J/m].
    pub energy_j_m: Vec<f64>,
    /// Relative energy drift $|W_{\text{end}} - W_0| / \max(W_0, \epsilon)$.
    pub energy_drift_rel: f64,
    /// Probe time histories: `probe_f0[probe_idx][step_idx]`.
    pub probe_f0: Vec<Vec<f64>>,
    pub probe_f1: Vec<Vec<f64>>,
    pub probe_f2: Vec<Vec<f64>>,
    /// Dominant resonance frequency [Hz] detected via Hann-windowed FFT of probe 0 (if available).
    pub peak_freq_hz: Option<f64>,
    /// Optional analytical reference frequency [Hz] (populated by cavity driver).
    pub reference_freq_hz: Option<f64>,
    /// Nodal coordinates `[x, y]` matching the layout of [`DgtdSnapshot`] (`cell * np + local_node`).
    pub node_x: Vec<f64>,
    pub node_y: Vec<f64>,
    pub snapshots: Vec<DgtdSnapshot>,
}

// =================================================================================================
// Reference Triangle Operators (P1 and P2)
// =================================================================================================

struct RefTriOps {
    np: usize,
    nfp: usize,
    /// Reference mass matrix (row-major `np * np`, integrates to `1/2` on constants).
    mass: Vec<f64>,
    /// Reference differentiation matrix `D_r` (row-major `np * np`).
    dr: Vec<f64>,
    /// Reference differentiation matrix `D_s` (row-major `np * np`).
    ds: Vec<f64>,
    /// Lift matrix for each local face `f in 0..3` (row-major `np * nfp`).
    lifts: [Vec<f64>; 3],
    /// Local node indices along each local face in CCW order.
    fnodes: [Vec<usize>; 3],
}

impl RefTriOps {
    fn build(order: usize) -> Result<Self, String> {
        let ord = order.clamp(1, 2);
        let np = if ord == 1 { 3 } else { 6 };
        let nfp = ord + 1;
        let tri_q = quad::triangle(2 * ord + 1);
        let mut mass = vec![0.0; np * np];
        let mut sr = vec![0.0; np * np];
        let mut ss = vec![0.0; np * np];
        for (xi, &w) in tri_q.pts.iter().zip(&tri_q.w) {
            let (v, dv) = lagrange_ref(2, ord, *xi);
            for i in 0..np {
                for j in 0..np {
                    mass[i * np + j] += w * v[i] * v[j];
                    sr[i * np + j] += w * v[i] * dv[j][0];
                    ss[i * np + j] += w * v[i] * dv[j][1];
                }
            }
        }

        let solve_cols = |rhs_rm: &[f64], ncols: usize| -> Result<Vec<f64>, String> {
            let mut out = vec![0.0; np * ncols];
            for col in 0..ncols {
                let b: Vec<f64> = (0..np).map(|r| rhs_rm[r * ncols + col]).collect();
                let x = solve_dense_real(&mass, &b, np)
                    .ok_or_else(|| "dgtd: reference triangle mass matrix is singular".to_string())?;
                for r in 0..np {
                    out[r * ncols + col] = x[r];
                }
            }
            Ok(out)
        };

        let dr = solve_cols(&sr, np)?;
        let ds = solve_cols(&ss, np)?;

        let ref_v = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]];
        let fnodes: [Vec<usize>; 3] = if ord == 1 {
            [vec![0, 1], vec![1, 2], vec![2, 0]]
        } else {
            [vec![0, 3, 1], vec![1, 4, 2], vec![2, 5, 0]]
        };
        let seg_q = quad::segment(2 * ord + 1);
        let mut lifts_vec = Vec::with_capacity(3);
        for f in 0..3 {
            let p0 = ref_v[TRI_EDGES[f][0]];
            let p1 = ref_v[TRI_EDGES[f][1]];
            let mut emat = vec![0.0; np * nfp];
            for (sp, &w) in seg_q.pts.iter().zip(&seg_q.w) {
                let t = sp[0];
                let xi = [p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]), 0.0];
                let (v, _) = lagrange_ref(2, ord, xi);
                for i in 0..np {
                    for (jj, &loc_j) in fnodes[f].iter().enumerate() {
                        emat[i * nfp + jj] += w * v[i] * v[loc_j];
                    }
                }
            }
            lifts_vec.push(solve_cols(&emat, nfp)?);
        }
        let lifts = [lifts_vec.remove(0), lifts_vec.remove(0), lifts_vec.remove(0)];
        Ok(Self { np, nfp, mass, dr, ds, lifts, fnodes })
    }
}

// =================================================================================================
// Per-Element Precomputed Geometry & Connectivity
// =================================================================================================

#[derive(Clone)]
struct ElemData {
    area: f64,
    rx: f64,
    ry: f64,
    sx: f64,
    sy: f64,
    eps: f64,
    mu: f64,
    inv_eps: f64,
    inv_mu: f64,
    sig_over_eps: f64,
    z_m: f64,
    y_m: f64,
    nx_f: [f64; 3],
    ny_f: [f64; 3],
    fscale: [f64; 3],
    /// `None` for boundary faces, `Some((z_p, y_p))` for interior neighbor faces.
    nbr_zy: [Option<(f64, f64)>; 3],
    /// Boundary condition when `nbr_zy[f]` is `None`.
    bnd_bc: [DgtdBc; 3],
    /// Flat indices into `(f0, f1, f2)` for the matching exterior trace nodes of face `f`.
    nbr_flat: [Vec<usize>; 3],
}

/// Probe locator storing element index and local Lagrange interpolation weights.
struct ProbeLoc {
    cell: usize,
    weights: Vec<f64>,
}

// =================================================================================================
// Built-In Mesh Generators
// =================================================================================================

/// Structured triangular mesh on rectangle $[0, L_x] \times [0, L_y]$ with alternating diagonals.
/// Boundary tags: `0` = left ($x=0$), `1` = right ($x=L_x$), `2` = bottom ($y=0$), `3` = top ($y=L_y$).
pub fn rect_tri_mesh(lx: f64, ly: f64, nx: usize, ny: usize) -> Result<SimplexMesh, String> {
    SimplexMesh::rectangle(0.0, 0.0, lx, ly, nx, ny)
}

/// Triangular mesh on rectangle $[0, L_x] \times [0, L_y]$ containing a circular inclusion of
/// radius `radius` centered at `(cx, cy)`.
///
/// Triangles inside the circle receive `region = 1` and exterior triangles receive `region = 0`.
/// Interior vertices within $0.35 h$ of the circle boundary are snapped radially onto the circle
/// whenever all incident triangles keep positive area $\ge 0.15$ of their original area, sharply
/// reducing geometric staircase error at the material interface.
pub fn rect_with_circle_mesh(
    lx: f64,
    ly: f64,
    cx: f64,
    cy: f64,
    radius: f64,
    nx: usize,
    ny: usize,
) -> Result<SimplexMesh, String> {
    if !(radius > 0.0) {
        return Err("rect_with_circle_mesh: radius must be positive".into());
    }
    let mut mesh = SimplexMesh::rectangle(0.0, 0.0, lx, ly, nx, ny)?;
    let hx = lx / nx.max(1) as f64;
    let hy = ly / ny.max(1) as f64;
    let h = hx.max(hy);
    let tol_bnd = 1e-9 * lx.max(ly);

    // Build vertex -> incident cells list
    let mut inc: Vec<Vec<usize>> = vec![Vec::new(); mesh.nodes.len()];
    for (ci, c) in mesh.cells.iter().enumerate() {
        for k in 0..3 {
            inc[c[k] as usize].push(ci);
        }
    }
    let orig_areas: Vec<f64> = (0..mesh.n_cells()).map(|c| mesh.measure(c)).collect();

    // Gently snap near-interface interior vertices onto the exact circle
    for v in 0..mesh.nodes.len() {
        let p = mesh.nodes[v];
        let on_outer = (p[0]).abs() < tol_bnd
            || (p[0] - lx).abs() < tol_bnd
            || (p[1]).abs() < tol_bnd
            || (p[1] - ly).abs() < tol_bnd;
        if on_outer {
            continue;
        }
        let dx = p[0] - cx;
        let dy = p[1] - cy;
        let r = dx.hypot(dy);
        if r > 1e-12 && (r - radius).abs() < 0.35 * h {
            let candidate = [cx + radius * dx / r, cy + radius * dy / r, 0.0];
            let old = mesh.nodes[v];
            mesh.nodes[v] = candidate;
            let ok = inc[v].iter().all(|&ci| {
                let c = mesh.cells[ci];
                let p0 = mesh.nodes[c[0] as usize];
                let p1 = mesh.nodes[c[1] as usize];
                let p2 = mesh.nodes[c[2] as usize];
                let a = 0.5 * ((p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0]));
                a >= 0.15 * orig_areas[ci]
            });
            if !ok {
                mesh.nodes[v] = old;
            }
        }
    }

    // Recompute regions from triangle centroids
    for ci in 0..mesh.n_cells() {
        let pts = mesh.cell_points(ci);
        let xm = (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0;
        let ym = (pts[0][1] + pts[1][1] + pts[2][1]) / 3.0;
        mesh.region[ci] = if (xm - cx).powi(2) + (ym - cy).powi(2) <= radius * radius { 1 } else { 0 };
    }
    Ok(mesh)
}

// =================================================================================================
// Solver Implementation
// =================================================================================================

/// Explicit 2D nodal DG-TD Maxwell solver with LSERK4 time stepping.
pub struct Dgtd2dSolver {
    cfg: Dgtd2dConfig,
    order: usize,
    ops: RefTriOps,
    elems: Vec<ElemData>,
    node_x: Vec<f64>,
    node_y: Vec<f64>,
    f0: Vec<f64>,
    f1: Vec<f64>,
    f2: Vec<f64>,
    res0: Vec<f64>,
    res1: Vec<f64>,
    res2: Vec<f64>,
    rhs0: Vec<f64>,
    rhs1: Vec<f64>,
    rhs2: Vec<f64>,
    probes: Vec<ProbeLoc>,
    t: f64,
    dt_cfl: f64,
}

impl Dgtd2dSolver {
    /// Constructs a DG-TD solver on a 2D [`SimplexMesh`], precomputing reference triangle
    /// operators, exact Rankine–Hugoniot neighbor connectivity, and the CFL time-step bound.
    pub fn new(cfg: Dgtd2dConfig, mesh: SimplexMesh) -> Result<Self, String> {
        if mesh.dim != 2 {
            return Err("dgtd: requires a 2D triangle SimplexMesh".into());
        }
        let order = cfg.order.clamp(1, 2);
        let ops = RefTriOps::build(order)?;
        let n_cells = mesh.n_cells();
        let np = ops.np;
        let nfp = ops.nfp;
        let total = n_cells * np;

        // Global edge -> (cell, local_face) lookup for interior coupling
        let mut edge_owner: HashMap<(u32, u32), Vec<(usize, usize)>> = HashMap::with_capacity(mesh.edges.len());
        for (ci, c) in mesh.cells.iter().enumerate() {
            for (f, le) in TRI_EDGES.iter().enumerate() {
                let (a, b) = (c[le[0]], c[le[1]]);
                let key = (a.min(b), a.max(b));
                edge_owner.entry(key).or_default().push((ci, f));
            }
        }
        let mut bnd_tag_map: HashMap<(usize, usize), u32> = HashMap::with_capacity(mesh.bnd.len());
        for b in &mesh.bnd {
            bnd_tag_map.insert((b.cell as usize, b.local as usize), b.tag);
        }

        // Physical nodal coordinates (vertex nodes, then edge midpoints for P2)
        let mut node_x = vec![0.0; total];
        let mut node_y = vec![0.0; total];
        for ci in 0..n_cells {
            let p = mesh.cell_points(ci);
            let base = ci * np;
            for k in 0..3 {
                node_x[base + k] = p[k][0];
                node_y[base + k] = p[k][1];
            }
            if order == 2 {
                for (k, le) in TRI_EDGES.iter().enumerate() {
                    node_x[base + 3 + k] = 0.5 * (p[le[0]][0] + p[le[1]][0]);
                    node_y[base + 3 + k] = 0.5 * (p[le[0]][1] + p[le[1]][1]);
                }
            }
        }

        let mat_of = |ci: usize| -> DgtdMaterial {
            let r = mesh.region[ci] as usize;
            cfg.region_materials.get(r).copied().unwrap_or_default()
        };

        let mut elems = Vec::with_capacity(n_cells);
        let mut min_r_over_c = f64::INFINITY;
        let mut max_sig_over_eps = 0.0_f64;

        for ci in 0..n_cells {
            let (g, area) = mesh.bary_grads(ci);
            let p = mesh.cell_points(ci);
            let m = mat_of(ci);
            let eps = EPS0 * m.eps_r.max(1e-6);
            let mu = MU0 * m.mu_r.max(1e-6);
            let z_m = (mu / eps).sqrt();
            let y_m = 1.0 / z_m;
            let sig_over_eps = m.sigma_e.max(0.0) / eps;
            let c_wave = 1.0 / (eps * mu).sqrt();
            max_sig_over_eps = max_sig_over_eps.max(sig_over_eps);

            let mut nx_f = [0.0; 3];
            let mut ny_f = [0.0; 3];
            let mut fscale = [0.0; 3];
            let mut perim = 0.0;
            let mut nbr_zy = [None; 3];
            let mut bnd_bc = [DgtdBc::Pec; 3];
            let mut nbr_flat: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];

            let cell = mesh.cells[ci];
            for (f, le) in TRI_EDGES.iter().enumerate() {
                let pa = p[le[0]];
                let pb = p[le[1]];
                let opp = p[TRI_OPP[f]];
                let tx = pb[0] - pa[0];
                let ty = pb[1] - pa[1];
                let el = tx.hypot(ty);
                perim += el;
                let mut nx = ty / el;
                let mut ny = -tx / el;
                let mid_x = 0.5 * (pa[0] + pb[0]);
                let mid_y = 0.5 * (pa[1] + pb[1]);
                if nx * (mid_x - opp[0]) + ny * (mid_y - opp[1]) < 0.0 {
                    nx = -nx;
                    ny = -ny;
                }
                nx_f[f] = nx;
                ny_f[f] = ny;
                fscale[f] = el / (2.0 * area);

                let (va, vb) = (cell[le[0]], cell[le[1]]);
                let key = (va.min(vb), va.max(vb));
                let nbr = edge_owner
                    .get(&key)
                    .and_then(|owners| owners.iter().copied().find(|&(oc, _)| oc != ci));
                if let Some((oc, of)) = nbr {
                    let om = mat_of(oc);
                    let o_eps = EPS0 * om.eps_r.max(1e-6);
                    let o_mu = MU0 * om.mu_r.max(1e-6);
                    let z_p = (o_mu / o_eps).sqrt();
                    nbr_zy[f] = Some((z_p, 1.0 / z_p));

                    // Match each face node geometrically to eliminate orientation ambiguity
                    let mut map = Vec::with_capacity(nfp);
                    for &ln in &ops.fnodes[f] {
                        let gx = node_x[ci * np + ln];
                        let gy = node_y[ci * np + ln];
                        let mut best_idx = oc * np + ops.fnodes[of][0];
                        let mut best_d2 = f64::INFINITY;
                        for &oln in &ops.fnodes[of] {
                            let ox = node_x[oc * np + oln];
                            let oy = node_y[oc * np + oln];
                            let d2 = (gx - ox).powi(2) + (gy - oy).powi(2);
                            if d2 < best_d2 {
                                best_d2 = d2;
                                best_idx = oc * np + oln;
                            }
                        }
                        map.push(best_idx);
                    }
                    nbr_flat[f] = map;
                } else {
                    let tag = bnd_tag_map.get(&(ci, f)).copied().unwrap_or(0) as usize;
                    bnd_bc[f] = cfg.bc_by_tag.get(tag).copied().unwrap_or(DgtdBc::Pec);
                    nbr_flat[f] = ops.fnodes[f].iter().map(|&ln| ci * np + ln).collect();
                }
            }

            let inradius = 2.0 * area / perim.max(1e-30);
            min_r_over_c = min_r_over_c.min(inradius / c_wave);

            elems.push(ElemData {
                area,
                rx: g[1][0],
                ry: g[1][1],
                sx: g[2][0],
                sy: g[2][1],
                eps,
                mu,
                inv_eps: 1.0 / eps,
                inv_mu: 1.0 / mu,
                sig_over_eps,
                z_m,
                y_m,
                nx_f,
                ny_f,
                fscale,
                nbr_zy,
                bnd_bc,
                nbr_flat,
            });
        }

        // Order-scaled CFL bound for LSERK4 + upwind DG (Hesthaven & Warburton 2008, §6.4)
        let cfl_safe = cfg.cfl.clamp(0.05, 0.95);
        let mut dt_cfl = (cfl_safe / (2 * order + 1) as f64) * min_r_over_c;
        if max_sig_over_eps > 0.0 {
            dt_cfl = dt_cfl.min(2.0 / max_sig_over_eps);
        }

        // Locate probe points inside enclosing triangles using barycentric coordinates
        let mut probes = Vec::with_capacity(cfg.probes.len());
        for &[px, py] in &cfg.probes {
            let mut best_c = 0usize;
            let mut best_min_l = f64::NEG_INFINITY;
            let mut best_xi = [1.0 / 3.0, 1.0 / 3.0, 0.0];
            for ci in 0..n_cells {
                let p0 = mesh.nodes[mesh.cells[ci][0] as usize];
                let e = &elems[ci];
                let dx = px - p0[0];
                let dy = py - p0[1];
                let l1 = e.rx * dx + e.ry * dy;
                let l2 = e.sx * dx + e.sy * dy;
                let l0 = 1.0 - l1 - l2;
                let min_l = l0.min(l1).min(l2);
                if min_l > best_min_l {
                    best_min_l = min_l;
                    best_c = ci;
                    best_xi = [l1, l2, 0.0];
                }
            }
            let (vals, _) = lagrange_ref(2, order, best_xi);
            probes.push(ProbeLoc { cell: best_c, weights: vals[..np].to_vec() });
        }

        Ok(Self {
            cfg,
            order,
            ops,
            elems,
            node_x,
            node_y,
            f0: vec![0.0; total],
            f1: vec![0.0; total],
            f2: vec![0.0; total],
            res0: vec![0.0; total],
            res1: vec![0.0; total],
            res2: vec![0.0; total],
            rhs0: vec![0.0; total],
            rhs1: vec![0.0; total],
            rhs2: vec![0.0; total],
            probes,
            t: 0.0,
            dt_cfl,
        })
    }

    /// Returns the CFL-bounded explicit time step [s].
    pub fn dt_cfl(&self) -> f64 {
        self.dt_cfl
    }

    /// Returns current simulation time [s].
    pub fn time(&self) -> f64 {
        self.t
    }

    /// Returns flat nodal coordinates `(x, y)` in layout `cell * np + local_node`.
    pub fn node_coords(&self) -> (&[f64], &[f64]) {
        (&self.node_x, &self.node_y)
    }

    /// Sets initial field values `(f0, f1, f2)` at every nodal point (`Ez, Hx, Hy` for TMz;
    /// `Hz, Ex, Ey` for TEz) and resets LSERK4 residual registers.
    pub fn set_initial_field(
        &mut self,
        fn0: impl Fn(f64, f64) -> f64,
        fn1: impl Fn(f64, f64) -> f64,
        fn2: impl Fn(f64, f64) -> f64,
    ) {
        for i in 0..self.f0.len() {
            let (x, y) = (self.node_x[i], self.node_y[i]);
            self.f0[i] = fn0(x, y);
            self.f1[i] = fn1(x, y);
            self.f2[i] = fn2(x, y);
        }
        self.res0.fill(0.0);
        self.res1.fill(0.0);
        self.res2.fill(0.0);
        self.t = 0.0;
    }

    /// Exact total electromagnetic energy $W(t) = \frac{1}{2}\int (\varepsilon |\mathbf{E}|^2 + \mu |\mathbf{H}|^2)\,dA$ [J/m]
    /// integrated with the consistent reference triangle mass matrix.
    pub fn energy(&self) -> f64 {
        let np = self.ops.np;
        let mass = &self.ops.mass;
        let is_tmz = self.cfg.polarization == DgtdPolarization::Tmz;
        let quad_form = |v: &[f64]| -> f64 {
            let mut s = 0.0;
            for i in 0..np {
                let mut mv = 0.0;
                for j in 0..np {
                    mv += mass[i * np + j] * v[j];
                }
                s += v[i] * mv;
            }
            s
        };
        (0..self.elems.len())
            .into_par_iter()
            .map(|c| {
                let base = c * np;
                let e = &self.elems[c];
                let q0 = quad_form(&self.f0[base..base + np]);
                let q1 = quad_form(&self.f1[base..base + np]);
                let q2 = quad_form(&self.f2[base..base + np]);
                let (c0, c12) = if is_tmz { (e.eps, e.mu) } else { (e.mu, e.eps) };
                // Physical mass matrix is 2 * area * M_ref; energy has factor 1/2 -> cancels to `area`
                e.area * (c0 * q0 + c12 * (q1 + q2))
            })
            .sum()
    }

    /// Evaluates the interpolated field triple `(f0, f1, f2)` at probe index `idx`.
    pub fn sample_probe(&self, idx: usize) -> [f64; 3] {
        let p = &self.probes[idx];
        let np = self.ops.np;
        let base = p.cell * np;
        let (mut v0, mut v1, mut v2) = (0.0, 0.0, 0.0);
        for (k, &w) in p.weights.iter().enumerate() {
            v0 += w * self.f0[base + k];
            v1 += w * self.f1[base + k];
            v2 += w * self.f2[base + k];
        }
        [v0, v1, v2]
    }

    /// Evaluates the semi-discrete DG right-hand side in parallel across all elements.
    fn eval_rhs(&mut self, t_stage: f64, source: &(impl Fn(f64, f64, f64) -> f64 + Sync)) {
        let np = self.ops.np;
        let nfp = self.ops.nfp;
        let ops = &self.ops;
        let elems = &self.elems;
        let f0 = &self.f0;
        let f1 = &self.f1;
        let f2 = &self.f2;
        let node_x = &self.node_x;
        let node_y = &self.node_y;
        let is_tmz = self.cfg.polarization == DgtdPolarization::Tmz;

        self.rhs0
            .par_chunks_mut(np)
            .zip(self.rhs1.par_chunks_mut(np))
            .zip(self.rhs2.par_chunks_mut(np))
            .enumerate()
            .for_each(|(c, ((r0, r1), r2))| {
                let e = &elems[c];
                let base = c * np;
                let u0 = &f0[base..base + np];
                let u1 = &f1[base..base + np];
                let u2 = &f2[base..base + np];

                // Volume derivatives: D_x = rx D_r + sx D_s, D_y = ry D_r + sy D_s
                let mut acc0 = [0.0; 6];
                let mut acc1 = [0.0; 6];
                let mut acc2 = [0.0; 6];
                for i in 0..np {
                    let (mut d0x, mut d0y) = (0.0, 0.0);
                    let (mut d1y, mut d2x) = (0.0, 0.0);
                    for j in 0..np {
                        let dr = ops.dr[i * np + j];
                        let ds = ops.ds[i * np + j];
                        let dx = e.rx * dr + e.sx * ds;
                        let dy = e.ry * dr + e.sy * ds;
                        d0x += dx * u0[j];
                        d0y += dy * u0[j];
                        d1y += dy * u1[j];
                        d2x += dx * u2[j];
                    }
                    if is_tmz {
                        acc0[i] = d2x - d1y;
                        acc1[i] = -d0y;
                        acc2[i] = d0x;
                    } else {
                        acc0[i] = -(d2x - d1y);
                        acc1[i] = d0y;
                        acc2[i] = -d0x;
                    }
                }

                // Exact Rankine-Hugoniot upwind numerical flux across all 3 local faces
                for f in 0..3 {
                    let loc = &ops.fnodes[f];
                    let nidx = &e.nbr_flat[f];
                    let nx = e.nx_f[f];
                    let ny = e.ny_f[f];
                    let sc = e.fscale[f];
                    let mut p0 = [0.0; 3];
                    let mut p1 = [0.0; 3];
                    let mut p2 = [0.0; 3];

                    for k in 0..nfp {
                        let li = loc[k];
                        let s0m = u0[li];
                        let s1m = u1[li];
                        let s2m = u2[li];
                        let t_m = nx * s2m - ny * s1m;

                        if is_tmz {
                            let (d_ht, d_ez) = if let Some((z_p, y_p)) = e.nbr_zy[f] {
                                let ni = nidx[k];
                                let ez_p = f0[ni];
                                let hx_p = f1[ni];
                                let hy_p = f2[ni];
                                let ht_p = nx * hy_p - ny * hx_p;
                                let d_ht = ((ez_p - s0m) + z_p * (ht_p - t_m)) / (e.z_m + z_p);
                                let d_ez = ((ht_p - t_m) + y_p * (ez_p - s0m)) / (e.y_m + y_p);
                                (d_ht, d_ez)
                            } else {
                                match e.bnd_bc[f] {
                                    DgtdBc::Pec => (-s0m / e.z_m, -s0m),
                                    DgtdBc::Pmc => (-t_m, -e.z_m * t_m),
                                    DgtdBc::SilverMullerAbc => {
                                        (-0.5 * (e.y_m * s0m + t_m), -0.5 * (s0m + e.z_m * t_m))
                                    }
                                    DgtdBc::Ibc { rs_ohm } => {
                                        let zs = rs_ohm.max(0.0);
                                        let ht_s = (e.z_m * t_m - s0m) / (e.z_m + zs);
                                        let ez_s = -zs * ht_s;
                                        (ht_s - t_m, ez_s - s0m)
                                    }
                                }
                            };
                            p0[k] = d_ht;
                            p1[k] = -ny * d_ez;
                            p2[k] = nx * d_ez;
                        } else {
                            let (d_hz, d_et) = if let Some((z_p, y_p)) = e.nbr_zy[f] {
                                let ni = nidx[k];
                                let hz_p = f0[ni];
                                let ex_p = f1[ni];
                                let ey_p = f2[ni];
                                let et_p = nx * ey_p - ny * ex_p;
                                let d_hz = (y_p * (hz_p - s0m) - (et_p - t_m)) / (e.y_m + y_p);
                                let d_et = (z_p * (et_p - t_m) - (hz_p - s0m)) / (e.z_m + z_p);
                                (d_hz, d_et)
                            } else {
                                match e.bnd_bc[f] {
                                    DgtdBc::Pec => (t_m / e.y_m, -t_m),
                                    DgtdBc::Pmc => (-s0m, -e.z_m * s0m),
                                    DgtdBc::SilverMullerAbc => {
                                        (0.5 * (t_m * e.y_m - s0m), 0.5 * (e.z_m * s0m - t_m))
                                    }
                                    DgtdBc::Ibc { rs_ohm } => {
                                        let zs = rs_ohm.max(0.0);
                                        let hz_s = (t_m + e.z_m * s0m) / (e.z_m + zs);
                                        let et_s = zs * hz_s;
                                        (hz_s - s0m, et_s - t_m)
                                    }
                                }
                            };
                            p0[k] = -d_et;
                            p1[k] = ny * d_hz;
                            p2[k] = -nx * d_hz;
                        }
                    }

                    let lift = &ops.lifts[f];
                    for i in 0..np {
                        let (mut l0, mut l1, mut l2) = (0.0, 0.0, 0.0);
                        for k in 0..nfp {
                            let w = lift[i * nfp + k];
                            l0 += w * p0[k];
                            l1 += w * p1[k];
                            l2 += w * p2[k];
                        }
                        acc0[i] += sc * l0;
                        acc1[i] += sc * l1;
                        acc2[i] += sc * l2;
                    }
                }

                // Scale by 1/eps and 1/mu, add Ohmic damping and external source J_z / M_z
                for i in 0..np {
                    let src = source(node_x[base + i], node_y[base + i], t_stage);
                    if is_tmz {
                        r0[i] = (acc0[i] + src) * e.inv_eps - e.sig_over_eps * u0[i];
                        r1[i] = acc1[i] * e.inv_mu;
                        r2[i] = acc2[i] * e.inv_mu;
                    } else {
                        r0[i] = (acc0[i] + src) * e.inv_mu;
                        r1[i] = acc1[i] * e.inv_eps - e.sig_over_eps * u1[i];
                        r2[i] = acc2[i] * e.inv_eps - e.sig_over_eps * u2[i];
                    }
                }
            });
    }

    /// Advances the solution by one LSERK4 step of size `dt` [s] with optional source current
    /// `source(x, y, t)` ($J_z$ [A/m²] for TMz, $M_z$ [V/m²] for TEz).
    pub fn step(&mut self, dt: f64, source: &(impl Fn(f64, f64, f64) -> f64 + Sync)) {
        for s in 0..5 {
            let t_stage = self.t + RK4C[s] * dt;
            self.eval_rhs(t_stage, source);
            let a = RK4A[s];
            let b = RK4B[s];
            self.res0
                .par_iter_mut()
                .zip(self.f0.par_iter_mut())
                .zip(self.rhs0.par_iter())
                .for_each(|((r, u), k)| {
                    *r = a * *r + dt * *k;
                    *u += b * *r;
                });
            self.res1
                .par_iter_mut()
                .zip(self.f1.par_iter_mut())
                .zip(self.rhs1.par_iter())
                .for_each(|((r, u), k)| {
                    *r = a * *r + dt * *k;
                    *u += b * *r;
                });
            self.res2
                .par_iter_mut()
                .zip(self.f2.par_iter_mut())
                .zip(self.rhs2.par_iter())
                .for_each(|((r, u), k)| {
                    *r = a * *r + dt * *k;
                    *u += b * *r;
                });
        }
        self.t += dt;
    }

    /// Integrates from the current time to `t_end` [s], recording exact electromagnetic energy,
    /// probe time series, optional nodal snapshots, and FFT peak resonance frequency.
    pub fn run(&mut self, t_end: f64, source: impl Fn(f64, f64, f64) -> f64 + Sync) -> Dgtd2dResult {
        let dt_req = self.cfg.fixed_dt.unwrap_or(self.dt_cfl).max(1e-18);
        let span = (t_end - self.t).max(0.0);
        let n_steps = (span / dt_req).ceil().max(1.0) as usize;
        let dt = if span > 0.0 { span / n_steps as f64 } else { dt_req };

        let mut times_s = Vec::with_capacity(n_steps + 1);
        let mut energy_j_m = Vec::with_capacity(n_steps + 1);
        let n_probes = self.probes.len();
        let mut probe_f0 = vec![Vec::with_capacity(n_steps + 1); n_probes];
        let mut probe_f1 = vec![Vec::with_capacity(n_steps + 1); n_probes];
        let mut probe_f2 = vec![Vec::with_capacity(n_steps + 1); n_probes];
        let mut snapshots = Vec::new();

        let record = |s: &Self,
                      times_s: &mut Vec<f64>,
                      energy_j_m: &mut Vec<f64>,
                      probe_f0: &mut [Vec<f64>],
                      probe_f1: &mut [Vec<f64>],
                      probe_f2: &mut [Vec<f64>]| {
            times_s.push(s.t);
            energy_j_m.push(s.energy());
            for p in 0..n_probes {
                let v = s.sample_probe(p);
                probe_f0[p].push(v[0]);
                probe_f1[p].push(v[1]);
                probe_f2[p].push(v[2]);
            }
        };

        record(self, &mut times_s, &mut energy_j_m, &mut probe_f0, &mut probe_f1, &mut probe_f2);
        snapshots.push(DgtdSnapshot {
            time_s: self.t,
            f0: self.f0.clone(),
            f1: self.f1.clone(),
            f2: self.f2.clone(),
        });

        for step in 1..=n_steps {
            self.step(dt, &source);
            record(self, &mut times_s, &mut energy_j_m, &mut probe_f0, &mut probe_f1, &mut probe_f2);
            if self.cfg.snapshot_every > 0 && step % self.cfg.snapshot_every == 0 && step < n_steps {
                snapshots.push(DgtdSnapshot {
                    time_s: self.t,
                    f0: self.f0.clone(),
                    f1: self.f1.clone(),
                    f2: self.f2.clone(),
                });
            }
        }
        snapshots.push(DgtdSnapshot {
            time_s: self.t,
            f0: self.f0.clone(),
            f1: self.f1.clone(),
            f2: self.f2.clone(),
        });

        let w0 = energy_j_m.first().copied().unwrap_or(0.0);
        let wf = energy_j_m.last().copied().unwrap_or(0.0);
        let energy_drift_rel = (wf - w0).abs() / w0.max(1e-300);
        let peak_freq_hz = probe_f0.first().and_then(|sig| detect_peak_frequency(&times_s, sig));

        Dgtd2dResult {
            order: self.order,
            polarization: self.cfg.polarization,
            n_cells: self.elems.len(),
            np_per_cell: self.ops.np,
            dt_s: dt,
            n_steps,
            times_s,
            energy_j_m,
            energy_drift_rel,
            probe_f0,
            probe_f1,
            probe_f2,
            peak_freq_hz,
            reference_freq_hz: None,
            node_x: self.node_x.clone(),
            node_y: self.node_y.clone(),
            snapshots,
        }
    }
}

// =================================================================================================
// FFT Peak Resonance Detection (Pure-Rust Radix-2 Cooley–Tukey)
// =================================================================================================

fn fft_radix2_inplace(buf: &mut [C64]) {
    let n = buf.len();
    if n <= 1 {
        return;
    }
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            buf.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = -2.0 * PI / len as f64;
        let wlen = C64::new(ang.cos(), ang.sin());
        for start in (0..n).step_by(len) {
            let mut w = C64::new(1.0, 0.0);
            for k in 0..(len / 2) {
                let u = buf[start + k];
                let v = buf[start + k + len / 2] * w;
                buf[start + k] = u + v;
                buf[start + k + len / 2] = u - v;
                w *= wlen;
            }
        }
        len <<= 1;
    }
}

/// Estimates the dominant oscillation frequency [Hz] from a uniformly sampled real probe signal
/// using a Hann window, zero-padded radix-2 FFT, and parabolic log-magnitude peak interpolation.
pub fn detect_peak_frequency(times_s: &[f64], signal: &[f64]) -> Option<f64> {
    let n = signal.len().min(times_s.len());
    if n < 8 {
        return None;
    }
    let dt = (times_s[n - 1] - times_s[0]) / (n - 1) as f64;
    if !(dt > 0.0 && dt.is_finite()) {
        return None;
    }
    let mean = signal[..n].iter().sum::<f64>() / n as f64;
    let var = signal[..n].iter().map(|&x| (x - mean).powi(2)).sum::<f64>() / n as f64;
    if var < 1e-24 {
        return None;
    }
    let mut n_fft = 1usize;
    while n_fft < n.max(4096) {
        n_fft <<= 1;
    }
    if n_fft > 65_536 {
        n_fft = 65_536;
    }
    let n_use = n.min(n_fft);
    let mut buf = vec![C64::new(0.0, 0.0); n_fft];
    for i in 0..n_use {
        let w = 0.5 * (1.0 - (2.0 * PI * i as f64 / (n_use - 1).max(1) as f64).cos());
        buf[i] = C64::new((signal[i] - mean) * w, 0.0);
    }
    fft_radix2_inplace(&mut buf);

    let half = n_fft / 2;
    let mut k_best = 1usize;
    let mut m_best = 0.0_f64;
    for k in 1..half {
        let m = buf[k].norm();
        if m > m_best {
            m_best = m;
            k_best = k;
        }
    }
    if m_best <= 0.0 {
        return None;
    }
    let mut k_peak = k_best as f64;
    if k_best > 1 && k_best + 1 < half {
        let lm = buf[k_best - 1].norm().max(1e-300).ln();
        let lc = buf[k_best].norm().max(1e-300).ln();
        let lp = buf[k_best + 1].norm().max(1e-300).ln();
        let denom = lm - 2.0 * lc + lp;
        if denom.abs() > 1e-12 {
            k_peak += (0.5 * (lm - lp) / denom).clamp(-0.5, 0.5);
        }
    }
    Some(k_peak / (n_fft as f64 * dt))
}

// =================================================================================================
// High-Level Validation & Example Drivers
// =================================================================================================

/// Runs the exact $\text{TM}_{11}$ rectangular PEC cavity eigenmode ($f_{11} = \frac{c_0}{2}\sqrt{L_x^{-2} + L_y^{-2}}$)
/// for `n_periods` oscillation periods and records energy conservation and FFT resonance frequency.
pub fn run_dgtd_cavity_mode(
    lx: f64,
    ly: f64,
    nx: usize,
    ny: usize,
    order: usize,
    n_periods: usize,
) -> Result<Dgtd2dResult, String> {
    let mesh = rect_tri_mesh(lx, ly, nx, ny)?;
    let cfg = Dgtd2dConfig {
        order: order.clamp(1, 2),
        polarization: DgtdPolarization::Tmz,
        cfl: 0.5,
        region_materials: vec![DgtdMaterial::vacuum()],
        bc_by_tag: vec![DgtdBc::Pec; 4],
        probes: vec![[0.37 * lx, 0.43 * ly], [0.5 * lx, 0.5 * ly]],
        snapshot_every: 0,
        fixed_dt: None,
    };
    let mut solver = Dgtd2dSolver::new(cfg, mesh)?;
    solver.set_initial_field(
        |x, y| (PI * x / lx).sin() * (PI * y / ly).sin(),
        |_x, _y| 0.0,
        |_x, _y| 0.0,
    );
    let f11 = 0.5 * C0 * (1.0 / (lx * lx) + 1.0 / (ly * ly)).sqrt();
    let t_end = (n_periods.max(1) as f64) / f11;
    let mut res = solver.run(t_end, |_x, _y, _t| 0.0);
    res.reference_freq_hz = Some(f11);
    Ok(res)
}

/// Propagates a right-going Gaussian plane-wave pulse through a dielectric slab of permittivity
/// `slab_eps_r` placed in $[0.50 L_x, 0.72 L_x]$ with Silver–Müller ABCs on left/right walls and
/// PMC symmetry walls on bottom/top, demonstrating the exact Rankine–Hugoniot material-interface
/// upwind flux.
///
/// Probe 0 sits at $x = 0.35 L_x$ (records incident + reflected pulses) and Probe 1 sits at
/// $x = 0.86 L_x$ (records the transmitted pulse).
pub fn run_dgtd_dielectric_pulse(
    lx: f64,
    ly: f64,
    slab_eps_r: f64,
    nx: usize,
    ny: usize,
    order: usize,
) -> Result<Dgtd2dResult, String> {
    if !(slab_eps_r >= 1.0) {
        return Err("dgtd_dielectric_pulse: slab_eps_r must be >= 1".into());
    }
    let mut mesh = rect_tri_mesh(lx, ly, nx, ny)?;
    let x_a = 0.50 * lx;
    let x_b = 0.72 * lx;
    for ci in 0..mesh.n_cells() {
        let pts = mesh.cell_points(ci);
        let xm = (pts[0][0] + pts[1][0] + pts[2][0]) / 3.0;
        mesh.region[ci] = if xm >= x_a && xm <= x_b { 1 } else { 0 };
    }
    let cfg = Dgtd2dConfig {
        order: order.clamp(1, 2),
        polarization: DgtdPolarization::Tmz,
        cfl: 0.5,
        region_materials: vec![DgtdMaterial::vacuum(), DgtdMaterial::dielectric(slab_eps_r, 0.0)],
        // Tag 0 left, 1 right (Silver-Muller ABC); 2 bottom, 3 top (PMC plane-wave guide)
        bc_by_tag: vec![DgtdBc::SilverMullerAbc, DgtdBc::SilverMullerAbc, DgtdBc::Pmc, DgtdBc::Pmc],
        probes: vec![[0.35 * lx, 0.5 * ly], [0.86 * lx, 0.5 * ly]],
        snapshot_every: 0,
        fixed_dt: None,
    };
    let mut solver = Dgtd2dSolver::new(cfg, mesh)?;
    let x0 = 0.22 * lx;
    let w = 0.055 * lx;
    solver.set_initial_field(
        |x, _y| (-((x - x0) / w).powi(2)).exp(),
        |_x, _y| 0.0,
        |x, _y| -(-((x - x0) / w).powi(2)).exp() / ETA0,
    );
    let slab_d = x_b - x_a;
    let t_end = 1.65 * (lx + slab_d * (slab_eps_r.sqrt() - 1.0)) / C0;
    Ok(solver.run(t_end, |_x, _y, _t| 0.0))
}
