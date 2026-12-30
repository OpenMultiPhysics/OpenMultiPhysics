//! Mixed (dual) formulation of the diffusion equation with Raviart–Thomas RT0 fluxes and piecewise
//! constant potentials (Raviart & Thomas 1977; Brezzi & Fortin 1991, §IV.1):
//!
//! ```text
//!   σ = −k ∇u,   ∇·σ = f   in Ω,    u = g on Γ_D,   σ·n = 0 on Γ_0
//!   (k⁻¹σ, τ) − (u, ∇·τ) = −⟨g, τ·n⟩_ΓD     ∀τ ∈ RT0 (τ·n = 0 on Γ_0)
//!   (∇·σ, v)             = (f, v)             ∀v ∈ P0
//! ```
//!
//! σ is the physical flux (heat flux [W/m²] for u = T, k = conductivity). Its DOFs are the fluxes
//! through the facets along their global normals [W/m in 2D, W in 3D], so the balance of every
//! cell, Σ_facets ±σ_F = ∫_T f, holds exactly (local conservation). Errors: ‖u − u_h‖ = O(h),
//! ‖σ − σ_h‖ = O(h), and u_h converges as O(h²) to u at the cell centroids (superconvergence;
//! prototype 1.92 → 1.99 on the unit square).

use super::assembly::Trip;
use super::direct::DirectSolver;
use super::mesh::SimplexMesh;
use super::quad;
use super::space::{Space, SpaceKind, rt0_basis};
use super::weakform::{At, Coef};

/// Solution of the mixed problem.
#[derive(Clone, Debug)]
pub struct MixedSolution {
    /// flux through every facet along its global normal [unit of σ × facet measure]
    pub flux: Vec<f64>,
    /// cell values of u
    pub u: Vec<f64>,
}

/// Solves the mixed diffusion problem. `dirichlet`: (tag, g) pairs; every other boundary tag is
/// impermeable (σ·n = 0). `k`: conductivity, `f`: source.
pub fn solve_mixed_poisson(
    mesh: &SimplexMesh,
    space: &Space,
    k: &Coef<f64>,
    f: &Coef<f64>,
    dirichlet: &[(u32, Coef<f64>)],
) -> Result<MixedSolution, String> {
    if space.kind != SpaceKind::Rt0 {
        return Err("mixed Poisson needs the RT0 space".into());
    }
    let ne = space.ndof;
    let nc = mesh.n_cells();
    let dim = mesh.dim;
    let rule = quad::simplex(dim, 2);
    let refm = if dim == 2 { 2.0 } else { 6.0 };
    let mut t: Vec<Trip<f64>> = Vec::new();
    let mut rhs = vec![0.0; ne + nc];
    let mut fixed = vec![false; ne];
    for c in 0..nc {
        let meas = mesh.measure(c);
        let p = mesh.cell_points(c);
        let nl = space.nloc;
        let mut ae = [[0.0; 4]; 4];
        for (xi, &w) in rule.pts.iter().zip(&rule.w) {
            let lam = if dim == 2 {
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
            let kv = k.at(&at);
            if !(kv > 0.0) {
                return Err(format!("mixed Poisson: the conductivity must be positive (cell {c}: {kv})"));
            }
            let wd = w * refm * meas;
            let b = rt0_basis(mesh, space, c, x, meas);
            for i in 0..nl {
                for j in 0..nl {
                    ae[i][j] +=
                        wd / kv * (b.val[i][0] * b.val[j][0] + b.val[i][1] * b.val[j][1] + b.val[i][2] * b.val[j][2]);
                }
            }
            // second block row with the sign flipped for symmetry: −(∇·σ, v) = −(f, v)
            rhs[ne + c] -= wd * f.at(&at);
        }
        let dofs = space.cell_dofs(c);
        let s = space.cell_signs(c);
        for i in 0..nl {
            for j in 0..nl {
                t.push((dofs[i], dofs[j], ae[i][j]));
            }
            // −(u, ∇·τ) and −(∇·σ, v): ∫_T div φ_i = s_i
            t.push((dofs[i], (ne + c) as u32, -s[i]));
            t.push(((ne + c) as u32, dofs[i], -s[i]));
        }
    }
    // boundary: Dirichlet load −⟨g, τ·n⟩ on Γ_D, σ·n = 0 elsewhere
    let frule = quad::simplex(dim - 1, 4);
    for b in &mesh.bnd {
        let fdof = b.facet as usize;
        let g = dirichlet.iter().find(|(tag, _)| *tag == b.tag).map(|(_, g)| g);
        let Some(g) = g else {
            fixed[fdof] = true;
            continue;
        };
        let c = b.cell as usize;
        let k = b.local as usize;
        let s = space.cell_signs(c)[k];
        // mean of g over the facet (φ·n_out = s/|F| on the facet)
        let fv: Vec<[f64; 3]> = mesh.facet_local(k).iter().map(|&v| mesh.nodes[mesh.cells[c][v] as usize]).collect();
        let mut gm = 0.0;
        let mut wsum = 0.0;
        for (q, &w) in frule.pts.iter().zip(&frule.w) {
            let mut x = fv[0];
            for i in 0..3 {
                x[i] += q[0] * (fv[1][i] - fv[0][i]) + if fv.len() > 2 { q[1] * (fv[2][i] - fv[0][i]) } else { 0.0 };
            }
            gm += w * g.at(&At { x, region: mesh.region[c], t: 0.0 });
            wsum += w;
        }
        rhs[fdof] -= s * gm / wsum;
    }
    // impermeable facets: σ_F = 0 (drop their rows and columns)
    let n = ne + nc;
    let map: Vec<u32> = {
        let mut m = vec![u32::MAX; n];
        let mut k = 0u32;
        for (i, mi) in m.iter_mut().enumerate() {
            if i >= ne || !fixed[i] {
                *mi = k;
                k += 1;
            }
        }
        m
    };
    let nr = map.iter().filter(|&&x| x != u32::MAX).count();
    let tr: Vec<Trip<f64>> = t
        .iter()
        .filter_map(|&(i, j, v)| {
            let (a, b) = (map[i as usize], map[j as usize]);
            (a != u32::MAX && b != u32::MAX).then_some((a, b, v))
        })
        .collect();
    let mut br = vec![0.0; nr];
    for i in 0..n {
        if map[i] != u32::MAX {
            br[map[i] as usize] = rhs[i];
        }
    }
    let solver = DirectSolver::factor(nr, &tr, false)?;
    let mut x = solver.solve(&br);
    // One step of iterative refinement removes threshold-pivoting drift on indefinite saddle-point solves.
    let mut res = br.clone();
    for &(i, j, v) in &tr {
        res[i as usize] -= v * x[j as usize];
    }
    let dx = solver.solve(&res);
    for (xi, dxi) in x.iter_mut().zip(&dx) {
        *xi += *dxi;
    }
    let mut flux = vec![0.0; ne];
    let mut u = vec![0.0; nc];
    for i in 0..n {
        if map[i] == u32::MAX {
            continue;
        }
        if i < ne {
            flux[i] = x[map[i] as usize];
        } else {
            u[i - ne] = x[map[i] as usize];
        }
    }
    Ok(MixedSolution { flux, u })
}

/// Flux vector σ_h at point x of cell c.
pub fn flux_at(mesh: &SimplexMesh, space: &Space, sol: &MixedSolution, c: usize, x: [f64; 3]) -> [f64; 3] {
    let meas = mesh.measure(c);
    let b = rt0_basis(mesh, space, c, x, meas);
    let dofs = space.cell_dofs(c);
    let mut s = [0.0; 3];
    for k in 0..space.nloc {
        for i in 0..3 {
            s[i] += sol.flux[dofs[k] as usize] * b.val[k][i];
        }
    }
    s
}

/// Net outflow of every cell, Σ_k s_k σ_k (equals ∫_T f to round-off).
pub fn cell_outflow(mesh: &SimplexMesh, space: &Space, sol: &MixedSolution) -> Vec<f64> {
    (0..mesh.n_cells())
        .map(|c| {
            let dofs = space.cell_dofs(c);
            let s = space.cell_signs(c);
            (0..space.nloc).map(|k| s[k] * sol.flux[dofs[k] as usize]).sum()
        })
        .collect()
}

/// L² errors ‖u − u_h‖, ‖σ − σ_h‖ and the centroid error (Σ |T| (u(x_T) − u_T)²)^½.
pub fn mixed_errors(
    mesh: &SimplexMesh,
    space: &Space,
    sol: &MixedSolution,
    u_ex: &dyn Fn([f64; 3]) -> f64,
    sigma_ex: &dyn Fn([f64; 3]) -> [f64; 3],
) -> (f64, f64, f64) {
    let rule = quad::simplex(mesh.dim, 4);
    let refm = if mesh.dim == 2 { 2.0 } else { 6.0 };
    let (mut eu, mut es, mut ec) = (0.0, 0.0, 0.0);
    for c in 0..mesh.n_cells() {
        let meas = mesh.measure(c);
        let p = mesh.cell_points(c);
        let mut cen = [0.0; 3];
        for v in 0..mesh.nv() {
            for i in 0..3 {
                cen[i] += p[v][i] / mesh.nv() as f64;
            }
        }
        ec += meas * (u_ex(cen) - sol.u[c]).powi(2);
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
            let wd = w * refm * meas;
            eu += wd * (u_ex(x) - sol.u[c]).powi(2);
            let sh = flux_at(mesh, space, sol, c, x);
            let se = sigma_ex(x);
            es += wd * ((sh[0] - se[0]).powi(2) + (sh[1] - se[1]).powi(2) + (sh[2] - se[2]).powi(2));
        }
    }
    (eu.sqrt(), es.sqrt(), ec.sqrt())
}
