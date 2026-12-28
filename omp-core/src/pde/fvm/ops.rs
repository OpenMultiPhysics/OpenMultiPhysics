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

use std::cell::RefCell;

use rayon::prelude::*;

use super::linalg::{LduMatrix, TopologyKey};
use super::mesh::{Mesh, V3, add, dot, scale};

/// Minimum cell/face count to parallelize FVM cell and face operators with Rayon.
const PAR_CELL_MIN: usize = 16384;

/// Pre-built cell-to-incident-face gather index across all mesh faces (`0..n_faces`), ordered by
/// strictly increasing face index per cell so parallel cell-gather loops match serial face-scatter
/// loops bit-for-bit without write races.
struct MeshCellFaces {
    topo_id: u64,
    ni: usize,
    key: TopologyKey,
    ptr: Vec<usize>,
    /// `(face_idx << 1) | is_neighbour` (`0` = owner of internal/boundary face, `1` = neighbour of internal face).
    face_enc: Vec<u32>,
}

impl MeshCellFaces {
    fn build(mesh: &Mesh) -> Option<Self> {
        let nc = mesh.n_cells();
        let ni = mesh.n_internal;
        let nf = mesh.n_faces();
        if nf >= (1usize << 31) {
            return None;
        }
        let mut deg = vec![0usize; nc];
        for f in 0..nf {
            deg[mesh.owner[f]] += 1;
            if f < ni {
                deg[mesh.neighbour[f]] += 1;
            }
        }
        let mut ptr = vec![0usize; nc + 1];
        for c in 0..nc {
            ptr[c + 1] = ptr[c] + deg[c];
        }
        let mut face_enc = vec![0u32; ptr[nc]];
        let mut cur = ptr[..nc].to_vec();
        for f in 0..nf {
            let p = mesh.owner[f];
            let pos = cur[p];
            cur[p] = pos + 1;
            face_enc[pos] = (f as u32) << 1;
            if f < ni {
                let n = mesh.neighbour[f];
                let pos_n = cur[n];
                cur[n] = pos_n + 1;
                face_enc[pos_n] = ((f as u32) << 1) | 1;
            }
        }
        Some(Self { topo_id: mesh.topo_id, ni, key: TopologyKey::new(nc, &mesh.owner, &mesh.neighbour), ptr, face_enc })
    }

    #[inline]
    fn matches(&self, mesh: &Mesh) -> bool {
        self.topo_id == mesh.topo_id
            && self.ni == mesh.n_internal
            && self.key.matches(mesh.n_cells(), &mesh.owner, &mesh.neighbour)
    }
}

thread_local! {
    static MESH_CELL_FACES: RefCell<Option<MeshCellFaces>> = const { RefCell::new(None) };
}

fn with_mesh_cell_faces<R>(mesh: &Mesh, f: impl FnOnce(Option<&MeshCellFaces>) -> R) -> R {
    if mesh.n_cells() < PAR_CELL_MIN || mesh.n_faces() >= (1usize << 31) {
        return f(None);
    }
    MESH_CELL_FACES.with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            let hit = guard.as_ref().is_some_and(|idx| idx.matches(mesh));
            if !hit {
                *guard = MeshCellFaces::build(mesh);
            }
            f(guard.as_ref())
        } else {
            f(None)
        }
    })
}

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
    if nc >= PAR_CELL_MIN {
        let par_res = with_mesh_cell_faces(mesh, |cf| {
            let cf = cf?;
            let chunk = (nc / (rayon::current_num_threads() * 4).max(1)).max(256);
            let mut g = vec![[0.0; 3]; nc];
            match scheme {
                GradScheme::Gauss => {
                    let passes = if mesh.skewed { 2 } else { 1 };
                    let mut gn = vec![[0.0; 3]; nc];
                    for pass in 0..passes {
                        let g_prev = &g;
                        gn.par_chunks_mut(chunk).enumerate().for_each(|(ci, g_chunk)| {
                            let base = ci * chunk;
                            for (k, gc) in g_chunk.iter_mut().enumerate() {
                                let c = base + k;
                                let mut acc = [0.0; 3];
                                for pos in cf.ptr[c]..cf.ptr[c + 1] {
                                    let enc = cf.face_enc[pos];
                                    let f = (enc >> 1) as usize;
                                    let is_nei = (enc & 1) != 0;
                                    let s = mesh.sf[f];
                                    if f < ni {
                                        let p = mesh.owner[f];
                                        let n = mesh.neighbour[f];
                                        let w = mesh.weight[f];
                                        let mut pf = w * phi[p] + (1.0 - w) * phi[n];
                                        if pass > 0 {
                                            pf +=
                                                dot(add(scale(g_prev[p], w), scale(g_prev[n], 1.0 - w)), mesh.skew[f]);
                                        }
                                        let sgn_pf = if is_nei { -pf } else { pf };
                                        acc = add(acc, scale(s, sgn_pf));
                                    } else {
                                        acc = add(acc, scale(s, bvals[f - ni]));
                                    }
                                }
                                let mut v = scale(acc, 1.0 / mesh.cell_volume[c]);
                                if pass + 1 == passes && mesh.dim == 2 {
                                    v[2] = 0.0;
                                }
                                *gc = v;
                            }
                        });
                        std::mem::swap(&mut g, &mut gn);
                    }
                }
                GradScheme::LeastSquares => {
                    g.par_chunks_mut(chunk).enumerate().for_each(|(ci, g_chunk)| {
                        let base = ci * chunk;
                        for (k, gc) in g_chunk.iter_mut().enumerate() {
                            let c = base + k;
                            let mut acc = [0.0; 3];
                            for pos in cf.ptr[c]..cf.ptr[c + 1] {
                                let enc = cf.face_enc[pos];
                                let f = (enc >> 1) as usize;
                                let is_nei = (enc & 1) != 0;
                                if f < ni {
                                    let p = mesh.owner[f];
                                    let n = mesh.neighbour[f];
                                    let dphi = phi[n] - phi[p];
                                    let coeff = if is_nei { mesh.lsq_nei[f] } else { mesh.lsq_own[f] };
                                    acc = add(acc, scale(coeff, dphi));
                                } else {
                                    acc = add(acc, scale(mesh.lsq_own[f], bvals[f - ni] - phi[c]));
                                }
                            }
                            if mesh.dim == 2 {
                                acc[2] = 0.0;
                            }
                            *gc = acc;
                        }
                    });
                }
            }
            Some(g)
        });
        if let Some(g) = par_res {
            return g;
        }
    }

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
    if ni >= PAR_CELL_MIN {
        let chunk = (ni / (rayon::current_num_threads() * 4).max(1)).max(256);
        out[..ni].par_chunks_mut(chunk).enumerate().for_each(|(ci, oc)| {
            let base = ci * chunk;
            for (k, v) in oc.iter_mut().enumerate() {
                let f = base + k;
                let w = mesh.weight[f];
                *v = w * phi[mesh.owner[f]] + (1.0 - w) * phi[mesh.neighbour[f]];
            }
        });
    } else {
        for f in 0..ni {
            let w = mesh.weight[f];
            out[f] = w * phi[mesh.owner[f]] + (1.0 - w) * phi[mesh.neighbour[f]];
        }
    }
    out[ni..].copy_from_slice(bvals);
    out
}

/// Linear interpolation with skewness correction (∇φ)_f · k_f to all faces (boundary faces: `bvals`).
pub fn interpolate_skew(mesh: &Mesh, phi: &[f64], bvals: &[f64], grad: &[V3]) -> Vec<f64> {
    let mut out = interpolate(mesh, phi, bvals);
    if mesh.skewed {
        let ni = mesh.n_internal;
        if ni >= PAR_CELL_MIN {
            let chunk = (ni / (rayon::current_num_threads() * 4).max(1)).max(256);
            out[..ni].par_chunks_mut(chunk).enumerate().for_each(|(ci, oc)| {
                let base = ci * chunk;
                for (k, v) in oc.iter_mut().enumerate() {
                    let f = base + k;
                    let w = mesh.weight[f];
                    let gf = add(scale(grad[mesh.owner[f]], w), scale(grad[mesh.neighbour[f]], 1.0 - w));
                    *v += dot(gf, mesh.skew[f]);
                }
            });
        } else {
            for f in 0..ni {
                let w = mesh.weight[f];
                let gf = add(scale(grad[mesh.owner[f]], w), scale(grad[mesh.neighbour[f]], 1.0 - w));
                out[f] += dot(gf, mesh.skew[f]);
            }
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
    let (u, dn, r_u, d_ud) =
        if flux >= 0.0 { (p, n, mesh.r_own[f], mesh.d[f]) } else { (n, p, mesh.r_nei[f], scale(mesh.d[f], -1.0)) };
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
            // Keep the skewness-corrected central value within [phi_U, phi_D] so the NVD blend
            // preserves boundedness on stretched, skewed meshes.
            let (lo, hi) = if phi[u] <= phi[dn] { (phi[u], phi[dn]) } else { (phi[dn], phi[u]) };
            let cd = cd.clamp(lo, hi);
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
pub fn assemble_transport(
    mesh: &Mesh,
    t: &Transport,
    fields: &[&[f64]],
    grads: &[&[V3]],
    bcs: &[&[Bc]],
    a: &mut LduMatrix,
    b: &mut [Vec<f64>],
) {
    let ni = mesh.n_internal;
    let m = fields.len();
    let nc = mesh.n_cells();

    if nc >= PAR_CELL_MIN && (1..=3).contains(&m) {
        let did_par = with_mesh_cell_faces(mesh, |cf| {
            let Some(cf) = cf else { return false };
            // 1. Parallel face-only upper / lower assembly (1-to-1 per internal face)
            let fchunk = (ni / (rayon::current_num_threads() * 4).max(1)).max(256);
            a.upper.par_chunks_mut(fchunk).zip(a.lower.par_chunks_mut(fchunk)).enumerate().for_each(
                |(ci, (uc, lc))| {
                    let base = ci * fchunk;
                    for (k, (uf, lf)) in uc.iter_mut().zip(lc.iter_mut()).enumerate() {
                        let f = base + k;
                        if let Some(flux) = t.flux {
                            let fl = flux[f];
                            *uf += fl.min(0.0);
                            *lf -= fl.max(0.0);
                        }
                        if let Some(gamma) = t.gamma {
                            let g = gamma[f] * mesh.dcoef[f];
                            *uf -= g;
                            *lf -= g;
                        }
                    }
                },
            );

            // 2. Parallel cell-gather assembly of diag and b[0..m] in exact increasing face-index order
            let eval_cell = |cell: usize, d_in: f64, b_in: [f64; 3]| -> (f64, [f64; 3]) {
                let mut d = d_in;
                let mut bv = b_in;
                let mut div_c = 0.0;
                for pos in cf.ptr[cell]..cf.ptr[cell + 1] {
                    let enc = cf.face_enc[pos];
                    let f = (enc >> 1) as usize;
                    let is_nei = (enc & 1) != 0;
                    if f < ni {
                        let p = mesh.owner[f];
                        let n = mesh.neighbour[f];
                        if let Some(flux) = t.flux {
                            let fl = flux[f];
                            if is_nei {
                                d += (-fl).max(0.0);
                                if t.bounded {
                                    div_c -= fl;
                                }
                            } else {
                                d += fl.max(0.0);
                                if t.bounded {
                                    div_c += fl;
                                }
                            }
                            if t.scheme != ConvScheme::Upwind && fl != 0.0 {
                                for c in 0..m {
                                    let phi = fields[c];
                                    let up = if fl >= 0.0 { phi[p] } else { phi[n] };
                                    let ho = ho_face_value(mesh, f, fl, phi, grads[c], t.scheme);
                                    let corr = fl * (ho - up);
                                    if is_nei {
                                        bv[c] += corr;
                                    } else {
                                        bv[c] -= corr;
                                    }
                                }
                            }
                        }
                        if let Some(gamma) = t.gamma {
                            let g = gamma[f] * mesh.dcoef[f];
                            d += g;
                            if t.nonorth {
                                let w = mesh.weight[f];
                                let tv = mesh.tvec[f];
                                if tv[0] != 0.0 || tv[1] != 0.0 || tv[2] != 0.0 {
                                    for c in 0..m {
                                        let gr = grads[c];
                                        let gf = add(scale(gr[p], w), scale(gr[n], 1.0 - w));
                                        let q = gamma[f] * dot(gf, tv);
                                        if is_nei {
                                            bv[c] -= q;
                                        } else {
                                            bv[c] += q;
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        let i = f - ni;
                        let p = cell;
                        let dn = mesh.wall_normal_distance(f);
                        let fixed = bcs[0][i].is_fixed();
                        if let Some(flux) = t.flux {
                            let fl = flux[f];
                            if fl != 0.0 {
                                if fixed {
                                    for c in 0..m {
                                        if let Bc::Value(v) = bcs[c][i] {
                                            bv[c] -= fl * v;
                                        }
                                    }
                                } else {
                                    d += fl;
                                    let r = mesh.r_own[f];
                                    let nn = mesh.normal(f);
                                    let rt = [r[0] - dn * nn[0], r[1] - dn * nn[1], r[2] - dn * nn[2]];
                                    for c in 0..m {
                                        if let Bc::Gradient(g) = bcs[c][i] {
                                            bv[c] -= fl * (g * dn + dot(grads[c][p], rt));
                                        }
                                    }
                                }
                                if t.bounded {
                                    div_c += fl;
                                }
                            }
                        }
                        if let Some(gamma) = t.gamma {
                            let gam = gamma[f];
                            if fixed {
                                let g = gam * mesh.dcoef[f];
                                d += g;
                                let tv = mesh.tvec[f];
                                for c in 0..m {
                                    if let Bc::Value(v) = bcs[c][i] {
                                        bv[c] += g * v;
                                        if t.nonorth {
                                            bv[c] += gam * dot(grads[c][p], tv);
                                        }
                                    }
                                }
                            } else {
                                for c in 0..m {
                                    if let Bc::Gradient(gr) = bcs[c][i] {
                                        bv[c] += gam * gr * mesh.mag_sf[f];
                                    }
                                }
                            }
                        }
                    }
                }
                if t.bounded {
                    d -= div_c;
                }
                (d, bv)
            };

            let chunk = (nc / (rayon::current_num_threads() * 4).max(1)).max(256);
            match m {
                1 => {
                    a.diag.par_chunks_mut(chunk).zip(b[0].par_chunks_mut(chunk)).enumerate().for_each(
                        |(ci, (dc, b0c))| {
                            let base = ci * chunk;
                            for k in 0..dc.len() {
                                let (d, bv) = eval_cell(base + k, dc[k], [b0c[k], 0.0, 0.0]);
                                dc[k] = d;
                                b0c[k] = bv[0];
                            }
                        },
                    );
                }
                2 => {
                    let (b0, rest) = b.split_at_mut(1);
                    a.diag
                        .par_chunks_mut(chunk)
                        .zip(b0[0].par_chunks_mut(chunk))
                        .zip(rest[0].par_chunks_mut(chunk))
                        .enumerate()
                        .for_each(|(ci, ((dc, b0c), b1c))| {
                            let base = ci * chunk;
                            for k in 0..dc.len() {
                                let (d, bv) = eval_cell(base + k, dc[k], [b0c[k], b1c[k], 0.0]);
                                dc[k] = d;
                                b0c[k] = bv[0];
                                b1c[k] = bv[1];
                            }
                        });
                }
                3 => {
                    let (b0, r1) = b.split_at_mut(1);
                    let (b1, r2) = r1.split_at_mut(1);
                    a.diag
                        .par_chunks_mut(chunk)
                        .zip(b0[0].par_chunks_mut(chunk))
                        .zip(b1[0].par_chunks_mut(chunk))
                        .zip(r2[0].par_chunks_mut(chunk))
                        .enumerate()
                        .for_each(|(ci, (((dc, b0c), b1c), b2c))| {
                            let base = ci * chunk;
                            for k in 0..dc.len() {
                                let (d, bv) = eval_cell(base + k, dc[k], [b0c[k], b1c[k], b2c[k]]);
                                dc[k] = d;
                                b0c[k] = bv[0];
                                b1c[k] = bv[1];
                                b2c[k] = bv[2];
                            }
                        });
                }
                _ => unreachable!(),
            }
            true
        });
        if did_par {
            return;
        }
    }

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
pub fn add_ddt(
    mesh: &Mesh,
    dt: f64,
    scheme: TimeScheme,
    old: &[&[f64]],
    old2: Option<&[&[f64]]>,
    a: &mut LduMatrix,
    b: &mut [Vec<f64>],
) {
    let nc = mesh.n_cells();
    if nc >= PAR_CELL_MIN {
        let chunk = (nc / (rayon::current_num_threads() * 4).max(1)).max(256);
        let vol = &mesh.cell_volume;
        match (scheme, old2) {
            (TimeScheme::Bdf2, Some(o2)) => {
                a.diag.par_chunks_mut(chunk).enumerate().for_each(|(ci, dc)| {
                    let base = ci * chunk;
                    for (k, d) in dc.iter_mut().enumerate() {
                        *d += 1.5 * (vol[base + k] / dt);
                    }
                });
                for c in 0..old.len() {
                    let o1c = old[c];
                    let o2c = o2[c];
                    b[c].par_chunks_mut(chunk).enumerate().for_each(|(ci, bc)| {
                        let base = ci * chunk;
                        for (k, bi) in bc.iter_mut().enumerate() {
                            let i = base + k;
                            let r = vol[i] / dt;
                            *bi += r * (2.0 * o1c[i] - 0.5 * o2c[i]);
                        }
                    });
                }
            }
            _ => {
                a.diag.par_chunks_mut(chunk).enumerate().for_each(|(ci, dc)| {
                    let base = ci * chunk;
                    for (k, d) in dc.iter_mut().enumerate() {
                        *d += vol[base + k] / dt;
                    }
                });
                for c in 0..old.len() {
                    let o1c = old[c];
                    b[c].par_chunks_mut(chunk).enumerate().for_each(|(ci, bc)| {
                        let base = ci * chunk;
                        for (k, bi) in bc.iter_mut().enumerate() {
                            let i = base + k;
                            *bi += (vol[i] / dt) * o1c[i];
                        }
                    });
                }
            }
        }
        return;
    }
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
    let nc = mesh.n_cells();
    let ni = mesh.n_internal;
    let m = fields.len();
    if nc >= PAR_CELL_MIN && (1..=3).contains(&m) {
        let did_par = with_mesh_cell_faces(mesh, |cf| {
            let Some(cf) = cf else { return false };
            let upper = &a.upper;
            let lower = &a.lower;
            let sum_off_cell = |i: usize| -> f64 {
                let mut s = 0.0;
                for pos in cf.ptr[i]..cf.ptr[i + 1] {
                    let enc = cf.face_enc[pos];
                    let f = (enc >> 1) as usize;
                    if f >= ni {
                        break; // faces are sorted: all boundary faces follow internal faces
                    }
                    s += if (enc & 1) == 0 { upper[f].abs() } else { lower[f].abs() };
                }
                s
            };
            let chunk = (nc / (rayon::current_num_threads() * 4).max(1)).max(256);
            match m {
                1 => {
                    let f0 = fields[0];
                    a.diag.par_chunks_mut(chunk).zip(b[0].par_chunks_mut(chunk)).enumerate().for_each(
                        |(ci, (dc, b0c))| {
                            let base = ci * chunk;
                            for k in 0..dc.len() {
                                let i = base + k;
                                let d0 = dc[k];
                                let dn = d0.abs().max(sum_off_cell(i)) / alpha;
                                b0c[k] += (dn - d0) * f0[i];
                                dc[k] = dn;
                            }
                        },
                    );
                }
                2 => {
                    let (f0, f1) = (fields[0], fields[1]);
                    let (b0, rest) = b.split_at_mut(1);
                    a.diag
                        .par_chunks_mut(chunk)
                        .zip(b0[0].par_chunks_mut(chunk))
                        .zip(rest[0].par_chunks_mut(chunk))
                        .enumerate()
                        .for_each(|(ci, ((dc, b0c), b1c))| {
                            let base = ci * chunk;
                            for k in 0..dc.len() {
                                let i = base + k;
                                let d0 = dc[k];
                                let dn = d0.abs().max(sum_off_cell(i)) / alpha;
                                let dd = dn - d0;
                                b0c[k] += dd * f0[i];
                                b1c[k] += dd * f1[i];
                                dc[k] = dn;
                            }
                        });
                }
                3 => {
                    let (f0, f1, f2) = (fields[0], fields[1], fields[2]);
                    let (b0, r1) = b.split_at_mut(1);
                    let (b1, r2) = r1.split_at_mut(1);
                    a.diag
                        .par_chunks_mut(chunk)
                        .zip(b0[0].par_chunks_mut(chunk))
                        .zip(b1[0].par_chunks_mut(chunk))
                        .zip(r2[0].par_chunks_mut(chunk))
                        .enumerate()
                        .for_each(|(ci, (((dc, b0c), b1c), b2c))| {
                            let base = ci * chunk;
                            for k in 0..dc.len() {
                                let i = base + k;
                                let d0 = dc[k];
                                let dn = d0.abs().max(sum_off_cell(i)) / alpha;
                                let dd = dn - d0;
                                b0c[k] += dd * f0[i];
                                b1c[k] += dd * f1[i];
                                b2c[k] += dd * f2[i];
                                dc[k] = dn;
                            }
                        });
                }
                _ => unreachable!(),
            }
            true
        });
        if did_par {
            return;
        }
    }
    let mut sum_off = vec![0.0; nc];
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
