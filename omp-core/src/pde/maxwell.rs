//! H(curl) problems with lowest-order Nédélec edge elements of the first kind: curl–curl and mass
//! matrices, the discrete gradient, and electromagnetic cavity eigenmodes
//!
//! ```text
//!   ∇×(ν ∇×E) = ω² ε E   in Ω,     n×E = 0 on Γ_PEC
//! ```
//!
//! (ν = 1/μ [m/H], ε [F/m]; with ν = ε = 1 the eigenvalues are k² = ω²/c² [1/m²]). In 2D the
//! field is in-plane (TE modes of a waveguide cross-section / transverse fields of a cylindrical
//! cavity) and the curl is the scalar ∂E_y/∂x − ∂E_x/∂y.
//!
//! Edge elements reproduce the de Rham sequence exactly (Bossavit 1998, "Computational
//! Electromagnetism", §5.3; Monk 2003, §5.5): the null space of the discrete curl is the gradient of
//! the P1 space (one zero eigenvalue per interior vertex for a simply connected domain), and the
//! nonzero discrete eigenvalues converge without spurious modes (Boffi 2010, "Finite element
//! approximation of eigenvalue problems", Acta Numerica 19, §17). The eigensolver deflates the
//! gradients: every iterate is made M-orthogonal to grad(P1) by w ← w − G (GᵀMG)⁻¹ GᵀM w.

use super::assembly::Trip;
use super::direct::{Csr, DirectSolver, Reduction};
use super::eigen::{EigenResult, dense_gen_eig, sym_eigs};
use super::mesh::SimplexMesh;
use super::quad;
use super::space::{Space, SpaceKind, nedelec_basis};
use super::weakform::{At, Coef};

/// Curl–curl (K) and mass (M) matrices over the edges.
#[derive(Clone, Debug)]
pub struct CurlCurlSystem {
    pub n: usize,
    pub k: Vec<Trip<f64>>,
    pub m: Vec<Trip<f64>>,
}

/// K_ij = ∫ ν curl φ_i · curl φ_j, M_ij = ∫ ε φ_i · φ_j with Nédélec functions (affine cells).
pub fn assemble_curl_curl(
    mesh: &SimplexMesh,
    space: &Space,
    nu: &Coef<f64>,
    eps: &Coef<f64>,
) -> Result<CurlCurlSystem, String> {
    if space.kind != SpaceKind::Nedelec1 {
        return Err("curl–curl assembly needs the Nédélec space".into());
    }
    let rule = quad::simplex(mesh.dim, 2);
    let nl = space.nloc;
    let mut k = Vec::with_capacity(mesh.n_cells() * nl * nl);
    let mut m = Vec::with_capacity(mesh.n_cells() * nl * nl);
    for c in 0..mesh.n_cells() {
        let (g, meas) = mesh.bary_grads(c);
        let p = mesh.cell_points(c);
        let mut ke = [[0.0; 6]; 6];
        let mut me = [[0.0; 6]; 6];
        for (xi, &w) in rule.pts.iter().zip(&rule.w) {
            let lam = if mesh.dim == 2 {
                [1.0 - xi[0] - xi[1], xi[0], xi[1], 0.0]
            } else {
                [1.0 - xi[0] - xi[1] - xi[2], xi[0], xi[1], xi[2]]
            };
            let mut x = [0.0; 3];
            for v in 0..mesh.nv() {
                for i in 0..3 {
                    x[i] += lam[v] * p[v][i];
                }
            }
            let at = At { x, region: mesh.region[c], t: 0.0 };
            // reference weights sum to 1/2 (1/6): scale by the cell measure
            let wd = w * meas * if mesh.dim == 2 { 2.0 } else { 6.0 };
            let (nuv, epv) = (nu.at(&at) * wd, eps.at(&at) * wd);
            let b = nedelec_basis(mesh, space, c, lam, &g);
            for i in 0..nl {
                for j in 0..nl {
                    let cc = b.dval[i][0] * b.dval[j][0] + b.dval[i][1] * b.dval[j][1] + b.dval[i][2] * b.dval[j][2];
                    let vv = b.val[i][0] * b.val[j][0] + b.val[i][1] * b.val[j][1] + b.val[i][2] * b.val[j][2];
                    ke[i][j] += nuv * cc;
                    me[i][j] += epv * vv;
                }
            }
        }
        let dofs = space.cell_dofs(c);
        for i in 0..nl {
            for j in 0..nl {
                k.push((dofs[i], dofs[j], ke[i][j]));
                m.push((dofs[i], dofs[j], me[i][j]));
            }
        }
    }
    Ok(CurlCurlSystem { n: space.ndof, k, m })
}

/// Discrete gradient G (edges × vertices): grad of the P1 hat function of vertex v in the Nédélec
/// basis, G[e][head] = +1, G[e][tail] = −1 for the global edge direction tail → head.
pub fn discrete_gradient(mesh: &SimplexMesh) -> Vec<Trip<f64>> {
    let mut g = Vec::with_capacity(2 * mesh.edges.len());
    for (e, ed) in mesh.edges.iter().enumerate() {
        g.push((e as u32, ed[0], -1.0));
        g.push((e as u32, ed[1], 1.0));
    }
    g
}

/// Cavity setup: PEC edges (on boundary facets with one of `pec_tags`, all boundary facets when
/// `None`) are fixed; returns the reduction over the edges, the reduced K and M, and the reduced
/// discrete gradient over the vertices that are not on the PEC boundary.
pub struct Cavity {
    pub red: Reduction,
    pub k: Vec<Trip<f64>>,
    pub m: Vec<Trip<f64>>,
    pub grad: Vec<Trip<f64>>,
    pub n_free_vertices: usize,
}

pub fn cavity(mesh: &SimplexMesh, sys: &CurlCurlSystem, pec_tags: Option<&[u32]>) -> Cavity {
    let fixed = mesh.boundary_edge_mask(pec_tags);
    let red = Reduction::new(&fixed);
    let vfix = mesh.boundary_vertex_mask(pec_tags);
    let vred = Reduction::new(&vfix);
    let grad: Vec<Trip<f64>> = discrete_gradient(mesh)
        .into_iter()
        .filter_map(|(e, v, s)| {
            let (re, rv) = (red.map[e as usize], vred.map[v as usize]);
            (re != u32::MAX && rv != u32::MAX).then_some((re, rv, s))
        })
        .collect();
    Cavity { k: red.restrict(&sys.k), m: red.restrict(&sys.m), grad, n_free_vertices: vred.n_free(), red }
}

/// The `nev` smallest nonzero cavity eigenvalues ω²με-scaled (k² for ν = ε = 1) with the gradient
/// null space deflated. Vectors are returned over all edges (zero on PEC edges).
pub fn maxwell_eigen(
    mesh: &SimplexMesh,
    sys: &CurlCurlSystem,
    pec_tags: Option<&[u32]>,
    nev: usize,
    tol: f64,
) -> Result<EigenResult, String> {
    let cav = cavity(mesh, sys, pec_tags);
    let n = cav.red.n_free();
    let nvf = cav.n_free_vertices;
    let mc = Csr::from_triplets(n, &cav.m);
    // GᵀMG (P1 stiffness with ε weights), SPD for the free vertices
    let gt: Vec<Trip<f64>> = cav.grad.iter().map(|&(e, v, s)| (v, e, s)).collect();
    let g_rows = Csr::from_triplets(n, &cav.grad);
    let gt_rows = Csr::from_triplets(nvf, &gt);
    let mut l = Vec::new();
    {
        // assemble GᵀMG column by column through sparse products: L = Gᵀ (M G)
        // (M G)_e,v = Σ_e' M_ee' G_e'v; done by triplet expansion
        let mut by_row: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
        for &(e, v, s) in &cav.grad {
            by_row[e as usize].push((v, s));
        }
        let mut mg: Vec<Trip<f64>> = Vec::new();
        for i in 0..n {
            for p in mc.row_ptr[i]..mc.row_ptr[i + 1] {
                let e2 = mc.col[p] as usize;
                for &(v, s) in &by_row[e2] {
                    mg.push((i as u32, v, mc.val[p] * s));
                }
            }
        }
        let mgc = Csr::from_triplets(n, &mg);
        for i in 0..n {
            for &(v1, s1) in &by_row[i] {
                for p in mgc.row_ptr[i]..mgc.row_ptr[i + 1] {
                    l.push((v1, mgc.col[p], s1 * mgc.val[p]));
                }
            }
        }
    }
    let lsolve = DirectSolver::factor(nvf, &l, true)?;
    let deflate = |w: &mut [f64]| {
        if nvf == 0 {
            return;
        }
        let mw = mc.mul(w);
        let rhs = gt_rows.mul(&mw);
        let y = lsolve.solve(&rhs);
        // w −= G y
        let mut gy = vec![0.0; n];
        for (i, gi) in gy.iter_mut().enumerate() {
            for p in g_rows.row_ptr[i]..g_rows.row_ptr[i + 1] {
                *gi += g_rows.val[p] * y[g_rows.col[p] as usize];
            }
        }
        for (wi, gi) in w.iter_mut().zip(gy) {
            *wi -= gi;
        }
    };
    let kd = Csr::from_triplets(n, &cav.k).diag();
    let md = mc.diag();
    let scale = kd.iter().sum::<f64>() / md.iter().sum::<f64>().max(1e-300);
    let sigma = -1e-3 * scale;
    let mut r = sym_eigs(n, &cav.k, &cav.m, nev, sigma, Some(&deflate as &dyn Fn(&mut [f64])), tol, 500)?;
    for v in r.vectors.iter_mut() {
        let mut full = vec![0.0; sys.n];
        cav.red.scatter(v, &mut full);
        *v = full;
    }
    Ok(r)
}

/// Full spectrum of the reduced cavity problem by a dense solve (small meshes, for verification):
/// ascending eigenvalues including the gradient null space.
pub fn cavity_spectrum_dense(
    mesh: &SimplexMesh,
    sys: &CurlCurlSystem,
    pec_tags: Option<&[u32]>,
) -> Result<(Vec<f64>, usize), String> {
    let cav = cavity(mesh, sys, pec_tags);
    let n = cav.red.n_free();
    if n > 4000 {
        return Err(format!("dense cavity spectrum: {n} edges is too many"));
    }
    let dense = |t: &[Trip<f64>]| {
        let mut d = vec![vec![0.0; n]; n];
        for &(i, j, v) in t {
            d[i as usize][j as usize] += v;
        }
        d
    };
    let (vals, _) = dense_gen_eig(&dense(&cav.k), &dense(&cav.m))?;
    Ok((vals, cav.n_free_vertices))
}
