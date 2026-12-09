//! Cell-centred finite-volume operators on a [`Mesh`]: boundary conditions of a scalar field,
//! gradients (Gauss linear, weighted least squares), face interpolation, and the assembly of the
//! generic transport equation
//!
//! ```text
//!   ∂φ/∂t + ∇·(u φ) − ∇·(Γ ∇φ) = S_u + S_p φ
//! ```
//!
//! in integral form over every cell, Σ_f F_f φ_f − Σ_f Γ_f (∇φ)_f · S_f = (S_u + S_p φ_P) V_P, with
//! the volume flux F_f = u_f · S_f [m³/s].
//!
//! * Convection: implicit first-order upwind plus an explicit deferred correction to the
//!   higher-order face value (Khosla & Rubin 1974): linear upwind (second order, Warming & Beam 1976),
//!   central, or bounded central differencing, the NVD composite of central / blended / upwind of
//!   Jasak, Weller & Gosman 1999 (Int. J. Numer. Meth. Fluids 31, "Gamma" scheme, β_m = 0.1).
//! * Diffusion: over-relaxed non-orthogonal correction (Jasak 1996, eq. 3.36 – 3.40): implicit
//!   Γ_f |E_f|/|d| (φ_N − φ_P), explicit Γ_f (∇φ)_f · T_f.
//! * Steady equations subtract the continuity error Σ_f F_f from the diagonal ("bounded"
//!   convection), so that a non-converged flux field cannot make the matrix lose diagonal dominance.
//! * Time: implicit Euler or BDF2 (second order, three time levels).
//! * Under-relaxation (Patankar 1980, §6.7) on the diagonal, made diagonally dominant first.

use super::linalg::LduMatrix;
use super::mesh::{dot, scale, add, Mesh, V3};

/// Boundary condition of a scalar field on one boundary face.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Bc {
    /// fixed face value
    Value(f64),
    /// fixed outward normal gradient ∂φ/∂n
    Gradient(f64),
}

impl Bc {
    /// face value from the owner value (gradient: φ_P + g · (d · n̂))
    #[inline]
    pub fn value(&self, phi_p: f64, dn: f64) -> f64 {
        match *self {
            Bc::Value(v) => v,
            Bc::Gradient(g) => phi_p + g * dn,
        }
    }
    pub fn is_fixed(&self) -> bool {
        matches!(self, Bc::Value(_))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GradScheme {
    /// Green–Gauss with linearly interpolated face values
    Gauss,
    /// weighted (1/|d|²) least squares over face neighbours (exact for linear fields on any mesh)
    LeastSquares,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConvScheme {
    Upwind,
    LinearUpwind,
    Central,
    /// bounded central differencing (NVD Gamma scheme)
    BoundedCentral,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TimeScheme {
    Euler,
    Bdf2,
}

/// Face values of boundary faces for the given BCs.
pub fn boundary_values(mesh: &Mesh, phi: &[f64], bc: &[Bc]) -> Vec<f64> {
    let ni = mesh.n_internal;
    (0..mesh.n_boundary())
        .map(|i| {
            let f = ni + i;
            bc[i].value(phi[mesh.owner[f]], mesh.wall_normal_distance(f))
        })
        .collect()
}

/// Face values of boundary faces with the tangential extrapolation of gradient conditions,
/// φ_b = φ_P + g (d·n̂) + ∇φ_P · (d − (d·n̂) n̂), which keeps zero-gradient faces consistent when the
/// owner centre is not on the face normal (triangles, skewed cells).
pub fn boundary_values_extrapolated(mesh: &Mesh, phi: &[f64], bc: &[Bc], grad: &[V3]) -> Vec<f64> {
    let ni = mesh.n_internal;
    (0..mesh.n_boundary())
        .map(|i| {
            let f = ni + i;
            let p = mesh.owner[f];
            match bc[i] {
                Bc::Value(v) => v,
                Bc::Gradient(g) => {
                    let n = mesh.normal(f);
                    let r = mesh.r_own[f];
                    let dn = dot(r, n);
                    let rt = [r[0] - dn * n[0], r[1] - dn * n[1], r[2] - dn * n[2]];
                    phi[p] + g * dn + dot(grad[p], rt)
                }
            }
        })
        .collect()
}

/// Boundary values and cell gradient of φ; on meshes with skewed boundary cells a second pass
/// uses the tangentially extrapolated boundary values of the first gradient.
pub fn grad_and_bvals(mesh: &Mesh, phi: &[f64], bc: &[Bc], scheme: GradScheme) -> (Vec<f64>, Vec<V3>) {
    let bv = boundary_values(mesh, phi, bc);
    let g = gradient(mesh, phi, &bv, scheme);
    if !mesh.skewed_boundary || bc.iter().all(|b| b.is_fixed()) {
        return (bv, g);
    }
    let bv = boundary_values_extrapolated(mesh, phi, bc, &g);
    let g = gradient(mesh, phi, &bv, scheme);
    (bv, g)
}

/// Cell gradient of φ with the boundary face values `bvals` (length `n_boundary`).
pub fn gradient(mesh: &Mesh, phi: &[f64], bvals: &[f64], scheme: GradScheme) -> Vec<V3> {
    let nc = mesh.n_cells();
    let ni = mesh.n_internal;
    let mut g = vec![[0.0; 3]; nc];
    match scheme {
        GradScheme::Gauss => {
            // Green–Gauss; on skewed meshes a second pass adds the skewness correction (∇φ)_f · k_f
            // to the face values with the first-pass gradient
            let passes = if mesh.skewed { 2 } else { 1 };
            for pass in 0..passes {
                let mut gn = vec![[0.0; 3]; nc];
                for f in 0..mesh.n_faces() {
                    let p = mesh.owner[f];
                    let s = mesh.sf[f];
                    if f < ni {
                        let n = mesh.neighbour[f];
                        let w = mesh.weight[f];
                        let mut pf = w * phi[p] + (1.0 - w) * phi[n];
                        if pass > 0 {
                            pf += dot(add(scale(g[p], w), scale(g[n], 1.0 - w)), mesh.skew[f]);
                        }
                        gn[p] = add(gn[p], scale(s, pf));
                        gn[n] = add(gn[n], scale(s, -pf));
                    } else {
                        gn[p] = add(gn[p], scale(s, bvals[f - ni]));
                    }
                }
                for c in 0..nc {
                    gn[c] = scale(gn[c], 1.0 / mesh.cell_volume[c]);
                }
                g = gn;
            }
        }
        GradScheme::LeastSquares => {
            for f in 0..mesh.n_faces() {
                let p = mesh.owner[f];
                if f < ni {
                    let n = mesh.neighbour[f];
                    let dphi = phi[n] - phi[p];
                    g[p] = add(g[p], scale(mesh.lsq_own[f], dphi));
                    g[n] = add(g[n], scale(mesh.lsq_nei[f], dphi));
                } else {
                    g[p] = add(g[p], scale(mesh.lsq_own[f], bvals[f - ni] - phi[p]));
                }
            }
        }
    }
    if mesh.dim == 2 {
        for v in g.iter_mut() {
            v[2] = 0.0;
        }
    }
    g
}

/// Linear interpolation to all faces (boundary faces: `bvals`).
pub fn interpolate(mesh: &Mesh, phi: &[f64], bvals: &[f64]) -> Vec<f64> {
    let ni = mesh.n_internal;
    let mut out = vec![0.0; mesh.n_faces()];
    for f in 0..ni {
        let w = mesh.weight[f];
        out[f] = w * phi[mesh.owner[f]] + (1.0 - w) * phi[mesh.neighbour[f]];
    }
    for i in 0..mesh.n_boundary() {
        out[ni + i] = bvals[i];
    }
    out
}

/// Linear interpolation with skewness correction (∇φ)_f · k_f to all faces (boundary faces: `bvals`).
pub fn interpolate_skew(mesh: &Mesh, phi: &[f64], bvals: &[f64], grad: &[V3]) -> Vec<f64> {
    let mut out = interpolate(mesh, phi, bvals);
    if mesh.skewed {
        for f in 0..mesh.n_internal {
            let w = mesh.weight[f];
            let gf = add(scale(grad[mesh.owner[f]], w), scale(grad[mesh.neighbour[f]], 1.0 - w));
            out[f] += dot(gf, mesh.skew[f]);
        }
    }
    out
}

/// Face value of the higher-order scheme on internal face `f` with upwind cell U and downwind D.
#[inline]
fn ho_face_value(mesh: &Mesh, f: usize, flux: f64, phi: &[f64], grad: &[V3], scheme: ConvScheme) -> f64 {
    let p = mesh.owner[f];
    let n = mesh.neighbour[f];
    let w = mesh.weight[f];
    let (u, dn, r_u, d_ud) = if flux >= 0.0 { (p, n, mesh.r_own[f], mesh.d[f]) } else { (n, p, mesh.r_nei[f], scale(mesh.d[f], -1.0)) };
    let mut cd = w * phi[p] + (1.0 - w) * phi[n];
    if mesh.skewed && matches!(scheme, ConvScheme::Central | ConvScheme::BoundedCentral) {
        cd += dot(add(scale(grad[p], w), scale(grad[n], 1.0 - w)), mesh.skew[f]);
    }
    match scheme {
        ConvScheme::Upwind => phi[u],
        ConvScheme::LinearUpwind => phi[u] + dot(grad[u], r_u),
        ConvScheme::Central => cd,
        ConvScheme::BoundedCentral => {
            // normalised upwind value φ̃_U = 1 − (φ_D − φ_U) / (2 ∇φ_U · d_UD)  (Jasak et al. 1999, eq. 11)
            let diff = phi[dn] - phi[u];
            let den = 2.0 * dot(grad[u], d_ud);
            if den.abs() < 1e-300 {
                // flat upwind gradient: a jump between U and D is not resolved, use upwind
                return phi[u];
            }
            let pt = 1.0 - diff / den;
            const BETA_M: f64 = 0.1;
            if pt <= 0.0 || pt >= 1.0 {
                phi[u]
            } else if pt >= BETA_M {
                cd
            } else {
                let g = pt / BETA_M;
                g * cd + (1.0 - g) * phi[u]
            }
        }
    }
}

/// Terms of a transport equation for `m` components sharing one matrix.
pub struct Transport<'a> {
    /// volume flux through every face [m³/s] (None: no convection)
    pub flux: Option<&'a [f64]>,
    /// face diffusivity Γ_f [m²/s] (all faces; None: no diffusion)
    pub gamma: Option<&'a [f64]>,
    pub scheme: ConvScheme,
    /// subtract the continuity error from the diagonal (steady equations)
    pub bounded: bool,
    /// explicit non-orthogonal correction of the diffusion term
    pub nonorth: bool,
}

/// Adds convection and diffusion of the components `fields[c]` (gradients `grads[c]`, boundary
/// conditions `bcs[c]`, all of the same kind per face) to `a` and the right-hand sides `b[c]`.
pub fn assemble_transport(mesh: &Mesh, t: &Transport, fields: &[&[f64]], grads: &[&[V3]], bcs: &[&[Bc]], a: &mut LduMatrix, b: &mut [Vec<f64>]) {
    let ni = mesh.n_internal;
    let m = fields.len();
    let nc = mesh.n_cells();
    let mut div = if t.bounded { vec![0.0; nc] } else { Vec::new() };
    for f in 0..ni {
        let p = mesh.owner[f];
        let n = mesh.neighbour[f];
        if let Some(flux) = t.flux {
            let fl = flux[f];
            a.diag[p] += fl.max(0.0);
            a.upper[f] += fl.min(0.0);
            a.diag[n] += (-fl).max(0.0);
            a.lower[f] -= fl.max(0.0);
            if t.bounded {
                div[p] += fl;
                div[n] -= fl;
            }
            if t.scheme != ConvScheme::Upwind && fl != 0.0 {
                for c in 0..m {
                    let phi = fields[c];
                    let up = if fl >= 0.0 { phi[p] } else { phi[n] };
                    let ho = ho_face_value(mesh, f, fl, phi, grads[c], t.scheme);
                    let corr = fl * (ho - up);
                    b[c][p] -= corr;
                    b[c][n] += corr;
                }
            }
        }
        if let Some(gamma) = t.gamma {
            let g = gamma[f] * mesh.dcoef[f];
            a.diag[p] += g;
            a.diag[n] += g;
            a.upper[f] -= g;
            a.lower[f] -= g;
            if t.nonorth {
                let w = mesh.weight[f];
                let tv = mesh.tvec[f];
                if tv[0] != 0.0 || tv[1] != 0.0 || tv[2] != 0.0 {
                    for c in 0..m {
                        let gr = grads[c];
                        let gf = add(scale(gr[p], w), scale(gr[n], 1.0 - w));
                        let q = gamma[f] * dot(gf, tv);
                        b[c][p] += q;
                        b[c][n] -= q;
                    }
                }
            }
        }
    }
    for i in 0..mesh.n_boundary() {
        let f = ni + i;
        let p = mesh.owner[f];
        let dn = mesh.wall_normal_distance(f);
        let fixed = bcs[0][i].is_fixed();
        if let Some(flux) = t.flux {
            let fl = flux[f];
            if fl != 0.0 {
                if fixed {
                    for c in 0..m {
                        if let Bc::Value(v) = bcs[c][i] {
                            b[c][p] -= fl * v;
                        }
                    }
                } else {
                    a.diag[p] += fl;
                    let r = mesh.r_own[f];
                    let nn = mesh.normal(f);
                    let rt = [r[0] - dn * nn[0], r[1] - dn * nn[1], r[2] - dn * nn[2]];
                    for c in 0..m {
                        if let Bc::Gradient(g) = bcs[c][i] {
                            b[c][p] -= fl * (g * dn + dot(grads[c][p], rt));
                        }
                    }
                }
                if t.bounded {
                    div[p] += fl;
                }
            }
        }
        if let Some(gamma) = t.gamma {
            let gam = gamma[f];
            if fixed {
                let g = gam * mesh.dcoef[f];
                a.diag[p] += g;
                let tv = mesh.tvec[f];
                for c in 0..m {
                    if let Bc::Value(v) = bcs[c][i] {
                        b[c][p] += g * v;
                        if t.nonorth {
                            b[c][p] += gam * dot(grads[c][p], tv);
                        }
                    }
                }
            } else {
                for c in 0..m {
                    if let Bc::Gradient(gr) = bcs[c][i] {
                        b[c][p] += gam * gr * mesh.mag_sf[f];
                    }
                }
            }
        }
    }
    if t.bounded {
        for c in 0..nc {
            a.diag[c] -= div[c];
        }
    }
}

/// Adds the implicit time derivative ∂φ/∂t V with old levels `old[c]` (and `old2[c]` for BDF2).
pub fn add_ddt(mesh: &Mesh, dt: f64, scheme: TimeScheme, old: &[&[f64]], old2: Option<&[&[f64]]>, a: &mut LduMatrix, b: &mut [Vec<f64>]) {
    let nc = mesh.n_cells();
    match (scheme, old2) {
        (TimeScheme::Bdf2, Some(o2)) => {
            for i in 0..nc {
                let r = mesh.cell_volume[i] / dt;
                a.diag[i] += 1.5 * r;
                for c in 0..old.len() {
                    b[c][i] += r * (2.0 * old[c][i] - 0.5 * o2[c][i]);
                }
            }
        }
        _ => {
            for i in 0..nc {
                let r = mesh.cell_volume[i] / dt;
                a.diag[i] += r;
                for c in 0..old.len() {
                    b[c][i] += r * old[c][i];
                }
            }
        }
    }
}

/// Implicit under-relaxation with factor α: D → max(D, Σ|A_PN|)/α, b += (D_new − D) φ.
pub fn relax(mesh: &Mesh, alpha: f64, fields: &[&[f64]], a: &mut LduMatrix, b: &mut [Vec<f64>]) {
    if alpha >= 1.0 {
        return;
    }
    let ni = mesh.n_internal;
    let mut sum_off = vec![0.0; mesh.n_cells()];
    for f in 0..ni {
        sum_off[mesh.owner[f]] += a.upper[f].abs();
        sum_off[mesh.neighbour[f]] += a.lower[f].abs();
    }
    for i in 0..a.diag.len() {
        let d0 = a.diag[i];
        let dd = d0.abs().max(sum_off[i]);
        let dn = dd / alpha;
        for c in 0..fields.len() {
            b[c][i] += (dn - d0) * fields[c][i];
        }
        a.diag[i] = dn;
    }
}

/// Fixes the values of the marked cells by elimination (the system stays symmetric if it was).
pub fn fix_cells(mesh: &Mesh, fixed: &[Option<f64>], a: &mut LduMatrix, b: &mut [f64]) {
    let ni = mesh.n_internal;
    for f in 0..ni {
        let p = mesh.owner[f];
        let n = mesh.neighbour[f];
        if let Some(vp) = fixed[p] {
            // row N loses the coupling to P
            b[n] -= a.lower[f] * vp;
            a.lower[f] = 0.0;
            a.upper[f] = 0.0;
        }
        if let Some(vn) = fixed[n] {
            b[p] -= a.upper[f] * vn;
            a.upper[f] = 0.0;
            a.lower[f] = 0.0;
        }
    }
    for (i, v) in fixed.iter().enumerate() {
        if let Some(v) = v {
            let d = a.diag[i].abs().max(1e-30);
            a.diag[i] = d;
            b[i] = d * v;
        }
    }
}

/// Cell values to mesh points: average of the cells around each point; points on faces of
/// `bvals` patches with fixed values take the mean of those face values instead.
pub fn cell_to_point(mesh: &Mesh, phi: &[f64], bfix: Option<(&[f64], &[bool])>) -> Vec<f64> {
    let np = mesh.points.len();
    let mut sum = vec![0.0; np];
    let mut cnt = vec![0.0; np];
    for (c, nodes) in mesh.cell_nodes.iter().enumerate() {
        for &n in nodes {
            sum[n] += phi[c];
            cnt[n] += 1.0;
        }
    }
    let mut out: Vec<f64> = (0..np).map(|i| if cnt[i] > 0.0 { sum[i] / cnt[i] } else { 0.0 }).collect();
    if let Some((bv, mask)) = bfix {
        let mut s2 = vec![0.0; np];
        let mut c2 = vec![0.0; np];
        for i in 0..mesh.n_boundary() {
            if !mask[i] {
                continue;
            }
            for &n in &mesh.face_nodes[mesh.n_internal + i] {
                s2[n] += bv[i];
                c2[n] += 1.0;
            }
        }
        for i in 0..np {
            if c2[i] > 0.0 {
                out[i] = s2[i] / c2[i];
            }
        }
    }
    out
}
