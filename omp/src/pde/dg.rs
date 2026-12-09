//! Discontinuous Galerkin (dG) finite elements on triangles: symmetric interior penalty (SIPG) for diffusion and
//! upwind fluxes for advection, on broken Lagrange P1 / P2 spaces.
//!
//! Solves the stationary coefficient-form problem of [`ScalarPde`] (2D meshes, straight cells)
//!
//! ```text
//!   −∇·(c ∇u) + β·∇u + a u = f   in Ω,      u = g on Γ_D,   n·(c∇u) = g_N on Γ_N,   n·(c∇u) = q (u_∞ − u) on Γ_R
//! ```
//!
//! with one independent set of `nloc` (3 or 6) Lagrange DOFs per cell (`dof = cell · nloc + k`, local order of
//! [`super::space::lagrange_ref`]). With `[v] = v⁻ − v⁺`, `{w} = ½(w⁻ + w⁺)` and `n_F` pointing from − to + on an
//! interior edge (`[v] = v`, `{w} = w`, `n_F = n` on the boundary), the bilinear form is (Arnold, Brezzi, Cockburn &
//! Marini 2002, "Unified analysis of discontinuous Galerkin methods for elliptic problems", *SIAM J. Numer. Anal.*
//! 39:1749–1779, SIPG; Di Pietro & Ern 2012, *Mathematical Aspects of Discontinuous Galerkin Methods*, eq. (2.34)
//! upwind advection–reaction and ch. 4 SIPG diffusion):
//!
//! ```text
//!   B(u, v) = Σ_K ∫_K (c ∇u·∇v + (β·∇u) v + a u v)
//!           − Σ_{F∈F_i ∪ Γ_D} ∫_F ({c∇u}·n_F [v] + {c∇v}·n_F [u] − σ_F [u][v])
//!           − Σ_{F∈F_i} ∫_F (β·n_F) [u] v_down                 (v_down: v on the downwind side of F)
//!           + Σ_{F∈Γ_D, β·n<0} ∫_F |β·n| u v  +  Σ_{F∈Γ_R} ∫_F q u v
//!   L(v)    = Σ_K ∫_K f v + Σ_{F∈Γ_D} ∫_F g (σ_F v − c∇v·n) + Σ_{F∈Γ_D, β·n<0} ∫_F |β·n| g v
//!           + Σ_{F∈Γ_N} ∫_F g_N v + Σ_{F∈Γ_R} ∫_F q u_∞ v
//! ```
//!
//! The upwind form is the centred flux `−(β·n_F)[u]{v}` plus the jump penalty `½|β·n_F|[u][v]` (Brezzi, Marini &
//! Süli 2004, *Math. Models Methods Appl. Sci.* 14:1893–1903), valid for variable β; inflow boundaries should carry a
//! Dirichlet condition (natural boundaries get no advective inflow term). The interior penalty
//! `σ_F = η c_F (p+1)(p+2)/2 · max_{K∋F} |F|/|K|` uses the trace inverse inequality of Warburton & Hesthaven
//! (2003, *CMAME* 192:2765–2773) for triangles with the safety factor `η` (default 3; Shahbazi 2005, *J. Comput. Phys.*
//! 205:401–407), `c_F` the larger diffusivity at the edge midpoint. The method is adjoint consistent, so the L²
//! error converges as `h^(p+1)` (Arnold et al. 2002, §3); numpy prototype on the unit square with the
//! alternating-diagonal mesh, u = sin(πx) sin(πy) + x y²: P1 L² rates 1.87 / 1.95 / 1.98, P2 2.91 / 2.97 (Poisson);
//! P1 1.98 / 2.03 / 2.01, P2 2.71 / 3.03 (c = 0.01, β = (1, 0.5)).

use super::mesh::SimplexMesh;
use super::quad;
use super::space::lagrange_ref;
use super::sparse::CsrMatrix;
use super::weakform::{At, Bc, ScalarPde};

/// Parameters of the interior-penalty discretization.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SipgOptions {
    /// Polynomial order of the broken Lagrange space (1 or 2).
    pub order: usize,
    /// Penalty safety factor `η` (> 1 for coercivity on shape-regular triangles; default 3).
    pub eta: f64,
}

impl Default for SipgOptions {
    fn default() -> Self {
        Self { order: 1, eta: 3.0 }
    }
}

/// Assembled dG system `A u = b` over the broken space.
#[derive(Clone, Debug)]
pub struct DgSystem {
    pub a: CsrMatrix<f64>,
    pub b: Vec<f64>,
    pub order: usize,
    /// DOFs per cell
    pub nloc: usize,
}

impl DgSystem {
    /// Number of unknowns `n_cells · nloc`.
    pub fn ndof(&self) -> usize {
        self.b.len()
    }
    /// Solves with the sparse direct LU.
    pub fn solve(&self) -> Result<Vec<f64>, String> {
        self.a.direct_solve(&self.b)
    }
}

/// Affine geometry of a triangle: vertex 0, gradients of the barycentric coordinates, area.
struct CellGeo {
    p0: [f64; 3],
    g: [[f64; 3]; 4],
    area: f64,
}

fn cell_geo(mesh: &SimplexMesh, c: usize) -> CellGeo {
    let (g, area) = mesh.bary_grads(c);
    CellGeo { p0: mesh.nodes[mesh.cells[c][0] as usize], g, area }
}

impl CellGeo {
    /// Reference coordinates ξ_j = λ_{j+1}(x) of a physical point.
    fn xi(&self, x: [f64; 3]) -> [f64; 3] {
        let d = [x[0] - self.p0[0], x[1] - self.p0[1], 0.0];
        [self.g[1][0] * d[0] + self.g[1][1] * d[1], self.g[2][0] * d[0] + self.g[2][1] * d[1], 0.0]
    }
    fn x(&self, xi: [f64; 3], p: &[[f64; 3]; 4]) -> [f64; 3] {
        let l0 = 1.0 - xi[0] - xi[1];
        let mut x = [0.0; 3];
        for i in 0..2 {
            x[i] = l0 * p[0][i] + xi[0] * p[1][i] + xi[1] * p[2][i];
        }
        x
    }
    /// Shape values and physical gradients at reference point ξ.
    fn basis(&self, order: usize, xi: [f64; 3]) -> ([f64; 6], [[f64; 2]; 6]) {
        let (n, dn) = lagrange_ref(2, order, xi);
        let mut v = [0.0; 6];
        let mut gr = [[0.0; 2]; 6];
        for k in 0..nloc_of(order) {
            v[k] = n[k];
            for i in 0..2 {
                gr[k][i] = dn[k][0] * self.g[1][i] + dn[k][1] * self.g[2][i];
            }
        }
        (v, gr)
    }
}

fn nloc_of(order: usize) -> usize {
    if order >= 2 { 6 } else { 3 }
}

fn beta_at(pde: &ScalarPde<f64>, at: &At) -> [f64; 2] {
    match &pde.beta {
        Some(b) => [b[0].at(at), b[1].at(at)],
        None => [0.0, 0.0],
    }
}

/// Assembles the SIPG / upwind dG system of a stationary scalar PDE on a 2D triangle mesh (`pde.da` is not used).
pub fn assemble_sipg(mesh: &SimplexMesh, pde: &ScalarPde<f64>, opts: &SipgOptions) -> Result<DgSystem, String> {
    if mesh.dim != 2 {
        return Err("dG (SIPG) assembly: 2D triangle meshes only".into());
    }
    if mesh.curved {
        return Err("dG (SIPG) assembly: straight-sided cells only".into());
    }
    let order = opts.order.clamp(1, 2);
    if !(opts.eta > 0.0) {
        return Err(format!("dG (SIPG): penalty factor η = {} must be positive", opts.eta));
    }
    let nloc = nloc_of(order);
    let nc = mesh.n_cells();
    let ndof = nc * nloc;
    let geo: Vec<CellGeo> = (0..nc).map(|c| cell_geo(mesh, c)).collect();
    let mut trips: Vec<(usize, usize, f64)> = Vec::with_capacity(nc * nloc * nloc * 4);
    let mut rhs = vec![0.0f64; ndof];
    let p_factor = ((order + 1) * (order + 2)) as f64 / 2.0;

    // ---- cell terms
    let rule = quad::triangle(2 * order + 2);
    for c in 0..nc {
        let gc = &geo[c];
        let pts = mesh.cell_points(c);
        let mut ke = [[0.0f64; 6]; 6];
        for (xi, &w) in rule.pts.iter().zip(&rule.w) {
            let x = gc.x(*xi, &pts);
            let at = At { x, region: mesh.region[c], t: 0.0 };
            let wd = w * 2.0 * gc.area;
            let (cc, aa, ff) = (pde.c.at(&at), pde.a.at(&at), pde.f.at(&at));
            let be = beta_at(pde, &at);
            let (n, g) = gc.basis(order, *xi);
            for i in 0..nloc {
                rhs[c * nloc + i] += wd * ff * n[i];
                for j in 0..nloc {
                    let diff = cc * (g[j][0] * g[i][0] + g[j][1] * g[i][1]);
                    let adv = (be[0] * g[j][0] + be[1] * g[j][1]) * n[i];
                    ke[i][j] += wd * (diff + adv + aa * n[j] * n[i]);
                }
            }
        }
        for i in 0..nloc {
            for j in 0..nloc {
                trips.push((c * nloc + i, c * nloc + j, ke[i][j]));
            }
        }
    }

    // ---- edge terms
    let mut owners: Vec<[(u32, u8); 2]> = vec![[(u32::MAX, 0), (u32::MAX, 0)]; mesh.edges.len()];
    for c in 0..nc {
        for k in 0..3 {
            let e = mesh.cell_edges[c][k] as usize;
            let slot = if owners[e][0].0 == u32::MAX { 0 } else { 1 };
            owners[e][slot] = (c as u32, k as u8);
        }
    }
    let mut tag = vec![u32::MAX; mesh.edges.len()];
    for b in &mesh.bnd {
        tag[b.facet as usize] = b.tag;
    }
    let seg = quad::segment(2 * order + 2);
    for (e, own) in owners.iter().enumerate() {
        let (c0, k0) = (own[0].0 as usize, own[0].1 as usize);
        let xa = mesh.nodes[mesh.edges[e][0] as usize];
        let xb = mesh.nodes[mesh.edges[e][1] as usize];
        let t = [xb[0] - xa[0], xb[1] - xa[1]];
        let len = (t[0] * t[0] + t[1] * t[1]).sqrt();
        // unit normal pointing out of cell c0
        let mut nrm = [t[1] / len, -t[0] / len];
        let opp = mesh.nodes[mesh.cells[c0][mesh.facet_opposite(k0)] as usize];
        let mid = [0.5 * (xa[0] + xb[0]), 0.5 * (xa[1] + xb[1])];
        if nrm[0] * (mid[0] - opp[0]) + nrm[1] * (mid[1] - opp[1]) < 0.0 {
            nrm = [-nrm[0], -nrm[1]];
        }
        let at_mid = |c: usize| At { x: [mid[0], mid[1], 0.0], region: mesh.region[c], t: 0.0 };
        if own[1].0 != u32::MAX {
            // interior edge: side 0 = '−', side 1 = '+'
            let c1 = own[1].0 as usize;
            let c_f = pde.c.at(&at_mid(c0)).max(pde.c.at(&at_mid(c1)));
            let sigma = opts.eta * c_f * p_factor * (len / geo[c0].area).max(len / geo[c1].area);
            let cells = [c0, c1];
            let sgn = [1.0f64, -1.0f64];
            let mut blk = [[[[0.0f64; 6]; 6]; 2]; 2]; // blk[side_i][side_j][i][j]
            for (s, &w) in seg.pts.iter().zip(&seg.w) {
                let x = [xa[0] + s[0] * t[0], xa[1] + s[0] * t[1], 0.0];
                let wl = w * len;
                let mut nv = [[0.0f64; 6]; 2];
                let mut gn = [[0.0f64; 6]; 2];
                let mut cv = [0.0f64; 2];
                for side in 0..2 {
                    let c = cells[side];
                    let (n, g) = geo[c].basis(order, geo[c].xi(x));
                    let at = At { x, region: mesh.region[c], t: 0.0 };
                    cv[side] = pde.c.at(&at);
                    for k in 0..nloc {
                        nv[side][k] = n[k];
                        gn[side][k] = g[k][0] * nrm[0] + g[k][1] * nrm[1];
                    }
                }
                let be = beta_at(pde, &At { x, region: mesh.region[c0], t: 0.0 });
                let bn = be[0] * nrm[0] + be[1] * nrm[1];
                let down = if bn > 0.0 { 1 } else { 0 };
                for si in 0..2 {
                    for sj in 0..2 {
                        for i in 0..nloc {
                            for j in 0..nloc {
                                // −{c∇u·n}[v] − {c∇v·n}[u] + σ[u][v]
                                let mut v = -0.5 * cv[sj] * gn[sj][j] * sgn[si] * nv[si][i]
                                    - 0.5 * cv[si] * gn[si][i] * sgn[sj] * nv[sj][j]
                                    + sigma * sgn[si] * sgn[sj] * nv[si][i] * nv[sj][j];
                                // −(β·n)[u] v_down
                                if si == down {
                                    v -= bn * sgn[sj] * nv[sj][j] * nv[si][i];
                                }
                                blk[si][sj][i][j] += wl * v;
                            }
                        }
                    }
                }
            }
            for si in 0..2 {
                for sj in 0..2 {
                    for i in 0..nloc {
                        for j in 0..nloc {
                            trips.push((cells[si] * nloc + i, cells[sj] * nloc + j, blk[si][sj][i][j]));
                        }
                    }
                }
            }
            continue;
        }
        // boundary edge
        let bc = pde.bc(tag[e]);
        let mut ke = [[0.0f64; 6]; 6];
        let base = c0 * nloc;
        let sigma = opts.eta * pde.c.at(&at_mid(c0)) * p_factor * len / geo[c0].area;
        for (s, &w) in seg.pts.iter().zip(&seg.w) {
            let x = [xa[0] + s[0] * t[0], xa[1] + s[0] * t[1], 0.0];
            let wl = w * len;
            let at = At { x, region: mesh.region[c0], t: 0.0 };
            let (n, g) = geo[c0].basis(order, geo[c0].xi(x));
            let gn: Vec<f64> = (0..nloc).map(|k| g[k][0] * nrm[0] + g[k][1] * nrm[1]).collect();
            match bc {
                Some(Bc::Dirichlet(r)) => {
                    let cc = pde.c.at(&at);
                    let gv = r.at(&at);
                    let be = beta_at(pde, &at);
                    let bn = be[0] * nrm[0] + be[1] * nrm[1];
                    let inflow = if bn < 0.0 { -bn } else { 0.0 };
                    for i in 0..nloc {
                        rhs[base + i] += wl * gv * (sigma * n[i] - cc * gn[i] + inflow * n[i]);
                        for j in 0..nloc {
                            ke[i][j] += wl * (-cc * gn[j] * n[i] - cc * gn[i] * n[j] + (sigma + inflow) * n[i] * n[j]);
                        }
                    }
                }
                Some(Bc::Neumann(gq)) => {
                    let gv = gq.at(&at);
                    for i in 0..nloc {
                        rhs[base + i] += wl * gv * n[i];
                    }
                }
                Some(Bc::Robin { q, u_inf }) => {
                    let (qv, uv) = (q.at(&at), u_inf.at(&at));
                    for i in 0..nloc {
                        rhs[base + i] += wl * qv * uv * n[i];
                        for j in 0..nloc {
                            ke[i][j] += wl * qv * n[i] * n[j];
                        }
                    }
                }
                None => {}
            }
        }
        for i in 0..nloc {
            for j in 0..nloc {
                if ke[i][j] != 0.0 {
                    trips.push((base + i, base + j, ke[i][j]));
                }
            }
        }
    }
    let a = CsrMatrix::from_triplets(ndof, ndof, &trips)?;
    Ok(DgSystem { a, b: rhs, order, nloc })
}

/// Value of the broken field `u` in cell `c` at the physical point `x`.
pub fn eval(mesh: &SimplexMesh, order: usize, u: &[f64], c: usize, x: [f64; 3]) -> f64 {
    let gc = cell_geo(mesh, c);
    let (n, _) = gc.basis(order, gc.xi(x));
    let nloc = nloc_of(order);
    (0..nloc).map(|k| n[k] * u[c * nloc + k]).sum()
}

/// Broken L² error ‖u_h − u‖ and broken H¹-seminorm error (when `grad` is given), rule of degree `deg`.
pub fn errors(
    mesh: &SimplexMesh,
    order: usize,
    u: &[f64],
    exact: &dyn Fn([f64; 3]) -> f64,
    grad: Option<&dyn Fn([f64; 3]) -> [f64; 3]>,
    deg: usize,
) -> (f64, f64) {
    let rule = quad::triangle(deg);
    let nloc = nloc_of(order);
    let (mut e0, mut e1) = (0.0f64, 0.0f64);
    for c in 0..mesh.n_cells() {
        let gc = cell_geo(mesh, c);
        let pts = mesh.cell_points(c);
        for (xi, &w) in rule.pts.iter().zip(&rule.w) {
            let x = gc.x(*xi, &pts);
            let (n, g) = gc.basis(order, *xi);
            let mut v = 0.0;
            let mut gv = [0.0f64; 2];
            for k in 0..nloc {
                let uk = u[c * nloc + k];
                v += n[k] * uk;
                gv[0] += g[k][0] * uk;
                gv[1] += g[k][1] * uk;
            }
            let wd = w * 2.0 * gc.area;
            e0 += wd * (v - exact(x)).powi(2);
            if let Some(gf) = grad {
                let ge = gf(x);
                e1 += wd * ((gv[0] - ge[0]).powi(2) + (gv[1] - ge[1]).powi(2));
            }
        }
    }
    (e0.sqrt(), e1.sqrt())
}

/// Boundary and volume integrals of a SIPG solution, for result channels and the conservation check.
#[derive(Clone, Debug, Default)]
pub struct DgBalance {
    /// Inflow `∫_F n·(ĉ∇u) ds` per boundary tag (outward normal n, so positive into the domain) with the numerical
    /// flux of the scheme: Dirichlet `c∇u_h·n − σ_F (u_h − g)`, Neumann `g_N`, Robin `q (u_∞ − u_h)`, zero flux 0.
    pub inflow: Vec<f64>,
    /// `∫_Ω f`
    pub source: f64,
    /// `∫_Ω a u_h`
    pub absorbed: f64,
    /// `∫_Ω u_h`
    pub integral: f64,
}

impl DgBalance {
    /// Relative conservation error `|Σ inflow + ∫ f − ∫ a u| / (Σ |inflow| + |∫ f| + |∫ a u|)`. Testing the SIPG form
    /// with `v = 1` on every cell gives exactly `Σ inflow + ∫ f − ∫ a u = 0` without convection, so this is round-off
    /// (with convection the advective boundary fluxes are not included).
    pub fn error(&self) -> f64 {
        let tot: f64 = self.inflow.iter().sum::<f64>() + self.source - self.absorbed;
        let scale = self.inflow.iter().map(|x| x.abs()).sum::<f64>() + self.source.abs() + self.absorbed.abs();
        tot.abs() / scale.max(1e-300)
    }
}

/// Boundary inflows per tag and the volume integrals of the broken solution `u` of [`assemble_sipg`] (same `pde` and
/// `opts`, so the penalty σ_F matches the assembled one).
pub fn balance(mesh: &SimplexMesh, pde: &ScalarPde<f64>, opts: &SipgOptions, u: &[f64]) -> DgBalance {
    let order = opts.order.clamp(1, 2);
    let nloc = nloc_of(order);
    let p_factor = ((order + 1) * (order + 2)) as f64 / 2.0;
    let ntag = mesh.bnd.iter().map(|b| b.tag as usize + 1).max().unwrap_or(0).max(mesh.tag_names.len());
    let mut out = DgBalance { inflow: vec![0.0; ntag], ..Default::default() };
    let rule = quad::triangle(2 * order + 2);
    for c in 0..mesh.n_cells() {
        let gc = cell_geo(mesh, c);
        let pts = mesh.cell_points(c);
        for (xi, &w) in rule.pts.iter().zip(&rule.w) {
            let x = gc.x(*xi, &pts);
            let at = At { x, region: mesh.region[c], t: 0.0 };
            let wd = w * 2.0 * gc.area;
            let (n, _) = gc.basis(order, *xi);
            let uh: f64 = (0..nloc).map(|k| n[k] * u[c * nloc + k]).sum();
            out.source += wd * pde.f.at(&at);
            out.absorbed += wd * pde.a.at(&at) * uh;
            out.integral += wd * uh;
        }
    }
    let seg = quad::segment(2 * order + 2);
    for b in &mesh.bnd {
        let c = b.cell as usize;
        let e = b.facet as usize;
        let gc = cell_geo(mesh, c);
        let xa = mesh.nodes[mesh.edges[e][0] as usize];
        let xb = mesh.nodes[mesh.edges[e][1] as usize];
        let t = [xb[0] - xa[0], xb[1] - xa[1]];
        let len = (t[0] * t[0] + t[1] * t[1]).sqrt();
        if !(len > 0.0) {
            continue;
        }
        // outward unit normal: away from the cell centroid
        let pts = mesh.cell_points(c);
        let cen = [(pts[0][0] + pts[1][0] + pts[2][0]) / 3.0, (pts[0][1] + pts[1][1] + pts[2][1]) / 3.0];
        let mut nrm = [t[1] / len, -t[0] / len];
        let mid = [0.5 * (xa[0] + xb[0]), 0.5 * (xa[1] + xb[1])];
        if nrm[0] * (mid[0] - cen[0]) + nrm[1] * (mid[1] - cen[1]) < 0.0 {
            nrm = [-nrm[0], -nrm[1]];
        }
        let at_mid = At { x: [mid[0], mid[1], 0.0], region: mesh.region[c], t: 0.0 };
        let sigma = opts.eta * pde.c.at(&at_mid) * p_factor * len / gc.area;
        let bc = pde.bc(b.tag);
        let mut q_in = 0.0;
        for (s, &w) in seg.pts.iter().zip(&seg.w) {
            let x = [xa[0] + s[0] * t[0], xa[1] + s[0] * t[1], 0.0];
            let wl = w * len;
            let at = At { x, region: mesh.region[c], t: 0.0 };
            let (n, g) = gc.basis(order, gc.xi(x));
            let mut uh = 0.0;
            let mut dn = 0.0;
            for k in 0..nloc {
                let uk = u[c * nloc + k];
                uh += n[k] * uk;
                dn += (g[k][0] * nrm[0] + g[k][1] * nrm[1]) * uk;
            }
            q_in += wl
                * match bc {
                    Some(Bc::Dirichlet(r)) => pde.c.at(&at) * dn - sigma * (uh - r.at(&at)),
                    Some(Bc::Neumann(gq)) => gq.at(&at),
                    Some(Bc::Robin { q, u_inf }) => q.at(&at) * (u_inf.at(&at) - uh),
                    None => 0.0,
                };
        }
        if let Some(v) = out.inflow.get_mut(b.tag as usize) {
            *v += q_in;
        }
    }
    out
}

/// Field nodes, display triangles and values of a broken solution: every cell carries its own `nloc` nodes (corners,
/// then for P2 the edge midpoints 01, 12, 20), so the display shows the inter-element jumps. P2 cells are split into
/// four display triangles.
pub fn display_mesh(mesh: &SimplexMesh, order: usize, u: &[f64]) -> (Vec<[f64; 2]>, Vec<[u32; 3]>, Vec<f64>) {
    let order = order.clamp(1, 2);
    let nloc = nloc_of(order);
    let nc = mesh.n_cells();
    let mut nodes = Vec::with_capacity(nc * nloc);
    let mut tris = Vec::with_capacity(nc * if order == 2 { 4 } else { 1 });
    for c in 0..nc {
        let p = mesh.cell_points(c);
        let base = (c * nloc) as u32;
        for k in 0..3 {
            nodes.push([p[k][0], p[k][1]]);
        }
        if order == 2 {
            for (a, b) in [(0, 1), (1, 2), (2, 0)] {
                nodes.push([0.5 * (p[a][0] + p[b][0]), 0.5 * (p[a][1] + p[b][1])]);
            }
            tris.push([base, base + 3, base + 5]);
            tris.push([base + 3, base + 1, base + 4]);
            tris.push([base + 5, base + 4, base + 2]);
            tris.push([base + 3, base + 4, base + 5]);
        } else {
            tris.push([base, base + 1, base + 2]);
        }
    }
    (nodes, tris, u[..(nc * nloc).min(u.len())].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pde::weakform::Coef;

    /// Linear fields are reproduced exactly by P1 SIPG (consistency).
    #[test]
    fn sipg_p1_reproduces_linear_field() {
        let mesh = SimplexMesh::rectangle(0.0, 0.0, 1.0, 1.0, 4, 4).unwrap();
        let ex = |x: [f64; 3]| 1.0 + 2.0 * x[0] - 0.5 * x[1];
        let mut pde = ScalarPde::poisson(Coef::constant(1.0), Coef::constant(0.0));
        for t in 0..4 {
            pde = pde.with_bc(t, Bc::Dirichlet(Coef::field(move |a: &At| ex(a.x))));
        }
        let sys = assemble_sipg(&mesh, &pde, &SipgOptions::default()).unwrap();
        let u = sys.solve().unwrap();
        let (e0, _) = errors(&mesh, 1, &u, &ex, None, 4);
        assert!(e0 < 1e-10, "L2 error {e0}");
    }

    /// The SIPG fluxes conserve: Σ inflow + ∫ f − ∫ a u = 0 to round-off, for mixed Dirichlet / Neumann / Robin
    /// groups, a source and absorption; the display mesh has one node per broken DOF.
    #[test]
    fn sipg_balance_is_conservative() {
        let mesh = SimplexMesh::rectangle(0.0, 0.0, 1.0, 0.5, 6, 3).unwrap();
        let mut pde = ScalarPde::poisson(Coef::constant(2.0), Coef::constant(3.0))
            .with_bc(0, Bc::Dirichlet(Coef::constant(1.0)))
            .with_bc(1, Bc::Robin { q: Coef::constant(5.0), u_inf: Coef::constant(-1.0) })
            .with_bc(3, Bc::Neumann(Coef::constant(0.7)));
        pde.a = Coef::constant(0.4);
        for order in [1, 2] {
            let opts = SipgOptions { order, eta: 3.0 };
            let u = assemble_sipg(&mesh, &pde, &opts).unwrap().solve().unwrap();
            let bal = balance(&mesh, &pde, &opts, &u);
            assert!(bal.error() < 1e-10, "P{order}: balance error {}", bal.error());
            assert!((bal.source - 3.0 * 0.5).abs() < 1e-12);
            assert!((bal.inflow[3] - 0.7).abs() < 1e-12, "Neumann inflow {}", bal.inflow[3]);
            let (nodes, tris, vals) = display_mesh(&mesh, order, &u);
            assert_eq!(nodes.len(), u.len());
            assert_eq!(vals.len(), u.len());
            assert_eq!(tris.len(), mesh.n_cells() * if order == 2 { 4 } else { 1 });
        }
    }
}
