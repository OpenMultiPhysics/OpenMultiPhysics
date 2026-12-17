//! `vibroacoustic_cavity`: a model component that couples the vibration of a flexible FE part (shell or
//! solid, from the Chrono Modal study) two ways with the air (or any acoustic fluid) enclosed in a
//! rectangular cavity behind it, with the formulation of [`super::vibroacoustic`].
//!
//! The cavity is the box `origin + [0, Lx] × [0, Ly] × [0, Lz]`, meshed with P1 / P2 tetrahedra
//! (Kuhn cubes of the mesh size h). One face of the box is the interface to the structure: the wetted
//! surface of the part wired to the `body` interface must lie in that face's plane (a part smaller than
//! the face leaves the rest of the face a rigid wall). The other faces are rigid or locally reacting
//! (specific impedance ζ ρc).
//!
//! The Modal study of Chrono gives the in-vacuo modes of the structure: natural frequency, generalized
//! mass and the displacement of the surface vertices ([`crate::wbm_link::ModalSurface`]). Their normal
//! components on the interface face are interpolated (barycentric on the surface triangles projected
//! onto the face) as the mode shapes φ_n of the coupling matrix C_nj = ∫_Γ φ_n N_j.
//!
//! Results:
//! * coupled natural frequencies with rigid walls (symmetric modal–modal form with the residual
//!   flexibility of the truncated cavity modes, [`super::vibroacoustic::Cavity::coupled_modes`]) and the
//!   share of the kinetic energy in the structure, next to the in-vacuo and rigid-wall cavity
//!   frequencies;
//! * optionally a frequency response (monolithic FE pressure + modal structure, structural loss factor
//!   η, wall impedance) to a point force on the structure or a monopole source (volume velocity) in the
//!   cavity: SPL and pressure at probe points, velocity at the drive point and the power balance
//!   (input, structural loss, power through the interface, wall absorption, source power).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::mesh::SimplexMesh;
use super::space::{Space, SpaceKind};
use super::sparse::C64;
use super::vibroacoustic::{Cavity, ModeShape, StructuralModes, point_source};
use crate::comp_def::{Cat, CompDef, Dim, Domain, Side, interface};
use crate::issue::Issue;
use crate::model::{Component, Project, StudyKind};
use crate::params::P;
use crate::run::{CaseResult, Curve, CurveDomain};
use crate::wbm_link::{ModalSurface, Spectrum};

pub const KIND: &str = "vibroacoustic_cavity";
/// Interface face of the box; the brick tags of [`SimplexMesh::brick`] are 0 x0, 1 x1, 2 y0, 3 y1, 4 z0, 5 z1.
pub const FACES: &[&str] = &["z max (top)", "z min (bottom)", "x min", "x max", "y min", "y max"];
const FACE_TAG: [u32; 6] = [5, 4, 0, 1, 2, 3];
pub const ELEMENTS: &[&str] = &["P1 (Tet4)", "P2 (Tet10)"];
pub const WALLS: &[&str] = &["Rigid", "Impedance (all other faces)"];
pub const EXCITATIONS: &[&str] =
    &["None (coupled modes only)", "Point force on the structure", "Point source in the cavity (volume velocity)"];
const EX_FORCE: &[&str] = &["Point force on the structure"];
const EX_SOURCE: &[&str] = &["Point source in the cavity (volume velocity)"];
const EX_RESPONSE: &[&str] = &["Point force on the structure", "Point source in the cavity (volume velocity)"];
const WALLS_IMPEDANCE: &[&str] = &["Impedance (all other faces)"];
/// Largest number of tetrahedra of the cavity mesh.
const MAX_CELLS: usize = 300_000;

pub fn is_cavity(kind: &str) -> bool {
    kind == KIND
}

const SPACING_MODES: &[&str] = &["Linear", "Logarithmic"];

crate::define_params! {
    /// Typed parameter schema and runtime accessor for `vibroacoustic_cavity`.
    pub struct VibroacousticCavityParams {
        lx: num("Cavity size x", "Cavity", "m", 0.5)
            .help("Interior dimension Lx of the rectangular acoustic cavity along the x axis [m]."),
        ly: num("Cavity size y", "Cavity", "m", 0.4)
            .help("Interior dimension Ly of the rectangular acoustic cavity along the y axis [m]."),
        lz: num("Cavity size z", "Cavity", "m", 0.1)
            .help("Interior dimension Lz of the rectangular acoustic cavity along the z axis [m]."),
        origin: vec3("Cavity corner (lowest x, y, z)", "Cavity", "m", [0.0, 0.0, -0.1])
            .help("The cavity is origin + [0, Lx] × [0, Ly] × [0, Lz] in model coordinates."),
        face: choice("Face in contact with the structure", "Cavity", FACES, FACES[0])
            .help("The wetted surface of the connected part must lie in the plane of this face (within half a mesh size)."),
        element: choice("Element", "Cavity", ELEMENTS, ELEMENTS[1])
            .help("P2: about 4 elements per wavelength suffice; P1 needs about 10."),
        h: num("Mesh size", "Cavity", "m", 0.05)
            .help("Target edge length h of the structured Kuhn-cube tetrahedral mesh inside the cavity [m]."),
        n_cavity_modes: int("Cavity modes", "Cavity", 20)
            .help("Rigid-wall cavity modes kept in the coupled modes (the truncated ones enter through their residual flexibility)."),
        residual: boolean("Residual flexibility of the truncated cavity modes", "Cavity", true)
            .help("Includes the static residual flexibility (added mass / stiffness correction) of acoustic cavity modes truncated above n_cavity_modes."),
        rho: num("Fluid density", "Fluid", "kg/m³", 1.204),
        c: num("Speed of sound", "Fluid", "m/s", 343.2)
            .help("Acoustic speed of sound c in the cavity fluid (air at 20 °C ≈ 343.2 m/s) [m/s]."),
        walls: choice("Other walls", "Fluid", WALLS, WALLS[0])
            .help("Impedance: locally reacting walls p = ζ ρc v_n on the five other faces (frequency response only; the coupled modes use rigid walls)."),
        zeta_re: num("Wall impedance ratio ζ, real part", "Fluid", "-", 10.0)
            .when("walls", WALLS_IMPEDANCE)
            .help("Real (resistive, energy-absorbing) part of the normalized specific wall impedance ζ = Z/(ρc) on the five non-interface cavity walls; must be ≥ 0 [-]."),
        zeta_im: num("Wall impedance ratio ζ, imaginary part", "Fluid", "-", 0.0)
            .when("walls", WALLS_IMPEDANCE)
            .help("Imaginary (reactive) part of the normalized specific wall impedance ζ = Z/(ρc) on the five non-interface cavity walls [-]."),
        eta: num("Structural loss factor η", "Structure", "-", 0.01)
            .help("Hysteretic structural damping loss factor η in K(1 + iη) used during harmonic frequency-response sweeps (η ≥ 0) [-]."),
        f_rigid: num("Ignore modes below", "Structure", "Hz", 0.1)
            .help("In-vacuo modes below this frequency (rigid-body modes of a free part) are not coupled."),
        excitation: choice("Excitation", "Frequency response", EXCITATIONS, EXCITATIONS[0])
            .help("Harmonic frequency-response driver: None (compute coupled modes only), harmonic point force on the structure, or acoustic monopole source inside the cavity."),
        force: num("Force amplitude", "Frequency response", "N", 1.0)
            .when("excitation", EX_FORCE)
            .help("Peak harmonic point-force amplitude applied to the nearest surface vertex of the coupled structural part [N]."),
        force_point: vec3("Force point (on the structure)", "Frequency response", "m", [0.1, 0.1, 0.0])
            .when("excitation", EX_FORCE)
            .help("The force acts on the surface vertex of the part nearest to this point."),
        force_dir: vec3("Force direction", "Frequency response", "-", [0.0, 0.0, -1.0])
            .when("excitation", EX_FORCE)
            .help("Direction vector of the harmonic point force in model coordinates (automatically normalized to unit length) [-]."),
        q_src: num("Source volume velocity amplitude", "Frequency response", "m³/s", 1.0e-4)
            .when("excitation", EX_SOURCE)
            .help("Peak harmonic monopole volume-velocity amplitude Q of the point acoustic source inside the cavity [m³/s]."),
        src_point: vec3("Source point (in the cavity)", "Frequency response", "m", [0.1, 0.1, -0.05])
            .when("excitation", EX_SOURCE)
            .help("Coordinates (x, y, z) of the acoustic monopole point source; must lie inside the cavity box [m]."),
        f_min: num("Lowest frequency", "Frequency response", "Hz", 20.0)
            .when("excitation", EX_RESPONSE)
            .help("Start frequency of the coupled harmonic frequency-response sweep (must be positive) [Hz]."),
        f_max: num("Highest frequency", "Frequency response", "Hz", 200.0)
            .when("excitation", EX_RESPONSE)
            .help("End frequency of the coupled harmonic frequency-response sweep (must exceed f_min) [Hz]."),
        n_freq: int("Number of frequencies", "Frequency response", 181)
            .when("excitation", EX_RESPONSE)
            .help("Number of frequency points evaluated between f_min and f_max (at least 1)."),
        spacing: choice("Spacing", "Frequency response", SPACING_MODES, "Linear")
            .when("excitation", EX_RESPONSE)
            .help("Distribution of frequency sweep samples between f_min and f_max: uniform Linear or geometric Logarithmic spacing."),
        probes: text("Probe points (x y z; x y z; ...)", "Frequency response", "")
            .when("excitation", EX_RESPONSE)
            .help("Points in the cavity where the SPL is recorded; empty: the cavity centre."),
    }
}

/// Library definition.
pub fn defs() -> Vec<CompDef> {
    vec![CompDef {
        kind: KIND,
        name: "Vibroacoustic Cavity (two-way)",
        dim: Dim::D3,
        cat: Cat::Analysis,
        also: &[],
        icon: "◫",
        chrono: "Chrono::Modal in-vacuo modes + FE acoustic cavity (two-way coupled)",
        description: "Air (or another acoustic fluid) enclosed in a rectangular cavity behind a flexible FE part, coupled two ways with the part's vibration: \
                      the structure moves the air and the air pressure loads the structure (trapped-air stiffening of the breathing modes, added mass of the others). \
                      Wire the 'body' interface to the FE shell or solid part whose surface forms one face of the box (the rest of that face is a rigid wall). \
                      Runs in the Modal study: the Chrono in-vacuo modes are coupled with the P1 / P2 finite-element pressure field of the cavity; results are the coupled natural frequencies \
                      with the share of the energy in the structure, and optionally the frequency response to a point force on the structure or a volume-velocity source in the cavity \
                      (SPL at probe points, drive-point velocity, power balance). Keep enough structural modes (Modal study: number of modes) and cavity modes above the frequencies of interest.",
        interfaces: vec![interface("body", Domain::Mech, false, Side::Left)],
        params: VibroacousticCavityParams::param_defs(),
    }]
}

// ------------------------------------------------------------------------------------ setup

/// Settings of one cavity (SI units).
#[derive(Clone, Debug)]
pub struct Config {
    pub name: String,
    pub size: [f64; 3],
    pub origin: [f64; 3],
    /// index into [`FACES`]
    pub face: usize,
    /// 1 or 2
    pub order: usize,
    pub h: f64,
    pub n_cavity_modes: usize,
    pub residual: bool,
    pub rho: f64,
    pub c: f64,
    /// specific wall impedance ratio ζ = Z/(ρc) of the other faces (None: rigid)
    pub zeta: Option<C64>,
    pub eta: f64,
    pub f_rigid: f64,
    /// index into [`EXCITATIONS`]
    pub excitation: usize,
    pub force: f64,
    pub force_point: [f64; 3],
    pub force_dir: [f64; 3],
    pub q_src: f64,
    pub src_point: [f64; 3],
    pub freqs: Vec<f64>,
    pub probes: Vec<[f64; 3]>,
}

/// Points `x y z; x y z; …` (also one per line).
fn parse_points(s: &str) -> Vec<[f64; 3]> {
    s.replace('\n', ";")
        .split(';')
        .filter_map(|t| {
            let v: Vec<f64> = t.split_whitespace().filter_map(|x| x.parse().ok()).collect();
            (v.len() == 3).then(|| [v[0], v[1], v[2]])
        })
        .collect()
}

impl Config {
    /// Reads the attributes of a `vibroacoustic_cavity` component.
    pub fn from_component(p: &P) -> Result<Config, String> {
        let vp = VibroacousticCavityParams::try_read(p)?;
        let size = [vp.lx, vp.ly, vp.lz];
        let origin = vp.origin;
        let face = FACES.iter().position(|f| *f == vp.face).unwrap_or(0);
        let order = if vp.element.starts_with("P1") { 1 } else { 2 };
        let zeta = if vp.walls == WALLS[1] { Some(C64::new(vp.zeta_re, vp.zeta_im)) } else { None };
        let excitation = EXCITATIONS.iter().position(|f| *f == vp.excitation).unwrap_or(0);
        let (f0, f1) = (vp.f_min, vp.f_max);
        let nf = vp.n_freq.max(1) as usize;
        let log = vp.spacing == "Logarithmic";
        let freqs: Vec<f64> = (0..nf)
            .map(|i| {
                let x = if nf > 1 { i as f64 / (nf - 1) as f64 } else { 0.0 };
                if log && f0 > 0.0 && f1 > 0.0 { f0 * (f1 / f0).powf(x) } else { f0 + (f1 - f0) * x }
            })
            .collect();
        let mut probes = parse_points(&vp.probes);
        if probes.is_empty() {
            probes.push([origin[0] + 0.5 * size[0], origin[1] + 0.5 * size[1], origin[2] + 0.5 * size[2]]);
        }
        Ok(Config {
            name: p.comp.name.clone(),
            size,
            origin,
            face,
            order,
            h: vp.h,
            n_cavity_modes: vp.n_cavity_modes.max(1) as usize,
            residual: vp.residual,
            rho: vp.rho,
            c: vp.c,
            zeta,
            eta: vp.eta,
            f_rigid: vp.f_rigid,
            excitation,
            force: vp.force,
            force_point: vp.force_point,
            force_dir: vp.force_dir,
            q_src: vp.q_src,
            src_point: vp.src_point,
            freqs,
            probes,
        })
    }

    /// Mesh divisions per direction.
    fn divisions(&self) -> [usize; 3] {
        let d = |l: f64| (l / self.h).ceil().max(1.0) as usize;
        [d(self.size[0]), d(self.size[1]), d(self.size[2])]
    }

    /// Checks of the numbers (also used by the model check).
    pub fn check(&self) -> Result<(), String> {
        if !self.size.iter().all(|&l| l > 0.0) {
            return Err("the cavity sizes Lx, Ly, Lz must be positive".into());
        }
        if !(self.h > 0.0) {
            return Err("the mesh size must be positive".into());
        }
        let n = self.divisions();
        let cells = 6 * n[0] * n[1] * n[2];
        if cells > MAX_CELLS {
            return Err(format!("mesh size h = {} m gives {cells} tetrahedra (limit {MAX_CELLS}): increase h", self.h));
        }
        if !(self.rho > 0.0 && self.c > 0.0) {
            return Err("the fluid density and the speed of sound must be positive".into());
        }
        if !(self.eta >= 0.0) {
            return Err("the structural loss factor must not be negative".into());
        }
        if let Some(z) = self.zeta
            && !(z.norm() > 0.0 && z.re >= 0.0)
        {
            return Err("the wall impedance ratio must be non-zero with a non-negative real part (passive wall)".into());
        }
        if self.excitation > 0 {
            if !(self.freqs.first().copied().unwrap_or(0.0) > 0.0) || self.freqs.iter().any(|f| !f.is_finite()) {
                return Err("the frequency range must be positive".into());
            }
            if self.freqs.len() > 1 && !(self.freqs[self.freqs.len() - 1] > self.freqs[0]) {
                return Err("the highest frequency must exceed the lowest one".into());
            }
        }
        if self.excitation == 2 && !self.inside(self.src_point) {
            return Err("the source point lies outside the cavity".into());
        }
        if self.excitation > 0 && self.probes.iter().any(|x| !self.inside(*x)) {
            return Err("a probe point lies outside the cavity".into());
        }
        Ok(())
    }

    fn inside(&self, x: [f64; 3]) -> bool {
        (0..3).all(|k| x[k] >= self.origin[k] - 1e-9 && x[k] <= self.origin[k] + self.size[k] + 1e-9)
    }

    /// Face normal axis, coordinate of the face plane and the sign of the normal into the fluid.
    fn face_plane(&self) -> (usize, f64, f64) {
        let tag = FACE_TAG[self.face] as usize;
        let axis = tag / 2;
        if tag % 2 == 1 { (axis, self.origin[axis] + self.size[axis], -1.0) } else { (axis, self.origin[axis], 1.0) }
    }
}

/// Normal displacement of the structural modes on the interface face: barycentric interpolation of the
/// vertex displacements over the structural surface triangles projected onto the face plane, zero where the
/// face is not covered by the structure (rigid wall).
pub struct FaceTrace {
    ua: usize,
    ub: usize,
    verts2: Vec<[f64; 2]>,
    tris: Vec<[u32; 3]>,
    /// distance of every candidate triangle's centroid from the face plane
    gap: Vec<f64>,
    /// normal displacement into the fluid, per mode and vertex
    vals: Vec<Vec<f64>>,
    lo: [f64; 2],
    cell: [f64; 2],
    nb: [usize; 2],
    buckets: Vec<Vec<u32>>,
}

impl FaceTrace {
    /// Candidate triangles: centroid within `gap_tol` of the plane and normal within 60° of the face normal.
    pub fn new(surf: &ModalSurface, modes: &[usize], axis: usize, plane: f64, n_in: f64, gap_tol: f64) -> FaceTrace {
        let (ua, ub) = ((axis + 1) % 3, (axis + 2) % 3);
        let verts2: Vec<[f64; 2]> = surf.verts.iter().map(|v| [v[ua], v[ub]]).collect();
        let mut tris = Vec::new();
        let mut gap = Vec::new();
        for t in &surf.tris {
            let (a, b, c) = (surf.verts[t[0] as usize], surf.verts[t[1] as usize], surf.verts[t[2] as usize]);
            let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
            let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
            let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            let nl = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if !(nl > 0.0) || n[axis].abs() < 0.5 * nl {
                continue;
            }
            let g = ((a[axis] + b[axis] + c[axis]) / 3.0 - plane).abs();
            if g <= gap_tol {
                tris.push(*t);
                gap.push(g);
            }
        }
        let vals: Vec<Vec<f64>> =
            modes.iter().map(|&m| surf.shapes[m].iter().map(|d| d[axis] * n_in).collect()).collect();
        let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
        for t in &tris {
            for &v in t {
                for k in 0..2 {
                    lo[k] = lo[k].min(verts2[v as usize][k]);
                    hi[k] = hi[k].max(verts2[v as usize][k]);
                }
            }
        }
        let side = (tris.len() as f64).sqrt().ceil().max(1.0) as usize;
        let nb = [side, side];
        let cell = [((hi[0] - lo[0]) / side as f64).max(1e-12), ((hi[1] - lo[1]) / side as f64).max(1e-12)];
        let mut buckets = vec![Vec::new(); nb[0] * nb[1]];
        if !tris.is_empty() {
            for (ti, t) in tris.iter().enumerate() {
                let (mut tl, mut th) = ([f64::MAX; 2], [f64::MIN; 2]);
                for &v in t {
                    for k in 0..2 {
                        tl[k] = tl[k].min(verts2[v as usize][k]);
                        th[k] = th[k].max(verts2[v as usize][k]);
                    }
                }
                let i0 = (((tl[0] - lo[0]) / cell[0]).floor().max(0.0) as usize).min(nb[0] - 1);
                let i1 = (((th[0] - lo[0]) / cell[0]).floor().max(0.0) as usize).min(nb[0] - 1);
                let j0 = (((tl[1] - lo[1]) / cell[1]).floor().max(0.0) as usize).min(nb[1] - 1);
                let j1 = (((th[1] - lo[1]) / cell[1]).floor().max(0.0) as usize).min(nb[1] - 1);
                for i in i0..=i1 {
                    for j in j0..=j1 {
                        buckets[i * nb[1] + j].push(ti as u32);
                    }
                }
            }
        }
        FaceTrace { ua, ub, verts2, tris, gap, vals, lo, cell, nb, buckets }
    }

    /// Number of candidate (wetted) triangles.
    pub fn n_tris(&self) -> usize {
        self.tris.len()
    }

    /// Candidate triangle containing the projection of `x` (the one nearest to the plane) and its barycentric
    /// coordinates.
    fn locate(&self, x: [f64; 3]) -> Option<(usize, [f64; 3])> {
        if self.tris.is_empty() {
            return None;
        }
        let q = [x[self.ua], x[self.ub]];
        let fi = ((q[0] - self.lo[0]) / self.cell[0]).floor();
        let fj = ((q[1] - self.lo[1]) / self.cell[1]).floor();
        if fi < -1.0 || fj < -1.0 || fi > self.nb[0] as f64 || fj > self.nb[1] as f64 {
            return None;
        }
        let i = (fi.max(0.0) as usize).min(self.nb[0] - 1);
        let j = (fj.max(0.0) as usize).min(self.nb[1] - 1);
        let mut best: Option<(usize, [f64; 3], f64)> = None;
        for &ti in &self.buckets[i * self.nb[1] + j] {
            let t = self.tris[ti as usize];
            let (a, b, c) = (self.verts2[t[0] as usize], self.verts2[t[1] as usize], self.verts2[t[2] as usize]);
            let det = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1]);
            if det.abs() < 1e-300 {
                continue;
            }
            let l1 = ((q[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (q[1] - a[1])) / det;
            let l2 = ((b[0] - a[0]) * (q[1] - a[1]) - (q[0] - a[0]) * (b[1] - a[1])) / det;
            let l0 = 1.0 - l1 - l2;
            let tol = 1e-9;
            if l0 >= -tol && l1 >= -tol && l2 >= -tol {
                let g = self.gap[ti as usize];
                if best.as_ref().is_none_or(|bb| g < bb.2) {
                    best = Some((ti as usize, [l0, l1, l2], g));
                }
            }
        }
        best.map(|b| (b.0, b.1))
    }

    /// Normal displacement (into the fluid) of mode `k` at the face point `x` [m per unit modal coordinate].
    pub fn value(&self, k: usize, x: [f64; 3]) -> f64 {
        match self.locate(x) {
            Some((ti, l)) => {
                let t = self.tris[ti];
                let v = &self.vals[k];
                l[0] * v[t[0] as usize] + l[1] * v[t[1] as usize] + l[2] * v[t[2] as usize]
            }
            None => 0.0,
        }
    }

    /// Share of the face (sampled on a 64 × 64 grid of cell centres) covered by the structure.
    pub fn coverage(&self, lo: [f64; 3], size: [f64; 3]) -> f64 {
        let n = 64;
        let mut hit = 0usize;
        for i in 0..n {
            for j in 0..n {
                let mut x = lo;
                x[self.ua] += size[self.ua] * (i as f64 + 0.5) / n as f64;
                x[self.ub] += size[self.ub] * (j as f64 + 0.5) / n as f64;
                if self.locate(x).is_some() {
                    hit += 1;
                }
            }
        }
        hit as f64 / (n * n) as f64
    }
}

// ------------------------------------------------------------------------------------ analysis

/// Results of [`analyse`].
#[derive(Clone, Debug, Default)]
pub struct Output {
    /// in-vacuo modes used (indices into the modal surface) and their frequencies [Hz]
    pub modes_used: Vec<usize>,
    pub f_vacuo: Vec<f64>,
    /// rigid-wall cavity frequencies [Hz] (the constant-pressure mode included as 0)
    pub f_cavity: Vec<f64>,
    /// coupled natural frequencies [Hz] and the share of the kinetic energy in the structure
    pub f_coupled: Vec<f64>,
    pub structural_fraction: Vec<f64>,
    /// coupled modes below the truncation limits (min of the highest in-vacuo and cavity frequency)
    pub n_valid: usize,
    /// share of the interface face covered by the structure
    pub coverage: f64,
    /// frequency response spectra (empty without excitation)
    pub spectra: Vec<Spectrum>,
    /// largest relative error of the two power balances over the sweep
    pub balance_error: f64,
    /// pressure DOFs
    pub ndof: usize,
}

fn spl(p_amp: f64) -> f64 {
    20.0 * (p_amp.max(1.0e-30) / std::f64::consts::SQRT_2 / 20.0e-6).log10()
}

/// Couples the in-vacuo modes of `surf` with the cavity of `cfg`.
pub fn analyse(
    cfg: &Config,
    surf: &ModalSurface,
    cancel: &AtomicBool,
    log: &mut dyn FnMut(String),
) -> Result<Output, String> {
    cfg.check()?;
    let name = &cfg.name;
    let nmodes = surf.freqs.len().min(surf.mass.len()).min(surf.shapes.len());
    let used: Vec<usize> = (0..nmodes)
        .filter(|&i| {
            surf.freqs[i] > cfg.f_rigid.max(0.0) && surf.mass[i] > 0.0 && surf.shapes[i].len() == surf.verts.len()
        })
        .collect();
    if used.is_empty() {
        return Err(format!(
            "{name}: no elastic in-vacuo mode of '{}' above {} Hz with a positive modal mass",
            surf.name, cfg.f_rigid
        ));
    }
    if used.len() < nmodes {
        log(format!(
            "{name}: {} of {} in-vacuo modes coupled (rigid-body modes below {} Hz skipped)",
            used.len(),
            nmodes,
            cfg.f_rigid
        ));
    }
    // cavity mesh and interface trace
    let n = cfg.divisions();
    let hi = [cfg.origin[0] + cfg.size[0], cfg.origin[1] + cfg.size[1], cfg.origin[2] + cfg.size[2]];
    let mesh = SimplexMesh::brick(cfg.origin, hi, n)?;
    let space = Space::new(&mesh, if cfg.order == 1 { SpaceKind::P1 } else { SpaceKind::P2 });
    let (axis, plane, n_in) = cfg.face_plane();
    let tag = FACE_TAG[cfg.face];
    let hmin = (0..3).map(|k| cfg.size[k] / n[k] as f64).fold(f64::MAX, f64::min);
    let gap_tol = (0.5 * hmin).max(1e-6 * cfg.size.iter().cloned().fold(0.0, f64::max));
    let trace = Arc::new(FaceTrace::new(surf, &used, axis, plane, n_in, gap_tol));
    if trace.n_tris() == 0 {
        return Err(format!(
            "{name}: no surface triangle of '{}' lies in the plane of the cavity face '{}' (coordinate {} = {} m, tolerance {} m): place the part on that face",
            surf.name,
            FACES[cfg.face],
            ["x", "y", "z"][axis],
            crate::model::fmt_num(plane),
            crate::model::fmt_num(gap_tol)
        ));
    }
    let coverage = trace.coverage(cfg.origin, cfg.size);
    log(format!(
        "{name}: {} × {} × {} cubes, {} tetrahedra, {} {} pressure DOFs; '{}' covers {:.1} % of the face '{}' ({} wetted triangles)",
        n[0],
        n[1],
        n[2],
        mesh.n_cells(),
        space.ndof,
        space.kind.name(),
        surf.name,
        100.0 * coverage,
        FACES[cfg.face],
        trace.n_tris()
    ));
    if coverage < 0.01 {
        return Err(format!("{name}: the structure covers less than 1 % of the interface face"));
    }
    let tr = trace.clone();
    let shape: ModeShape = Arc::new(move |k: usize, x: [f64; 3]| tr.value(k, x));
    let modes = StructuralModes {
        omega: used.iter().map(|&i| 2.0 * std::f64::consts::PI * surf.freqs[i]).collect(),
        mass: used.iter().map(|&i| surf.mass[i]).collect(),
        shape,
    };
    let deg = 2 * cfg.order + 4;
    let mut cav = Cavity::new(&mesh, &space, cfg.rho, cfg.c, &[tag], &modes, deg)?;
    if let Some(z) = cfg.zeta {
        let others: Vec<u32> = (0..6u32).filter(|&t| t != tag).collect();
        cav.add_wall(&mesh, &space, &others, z * (cfg.rho * cfg.c))?;
    }
    if cancel.load(Ordering::Relaxed) {
        return Err(crate::run::STOPPED.into());
    }
    // coupled modes (rigid walls)
    let cm = cav.coupled_modes(&modes, cfg.n_cavity_modes, cfg.residual)?;
    let f_coupled = cm.frequencies_hz();
    let f_cavity: Vec<f64> =
        cm.cavity_omega2.iter().map(|l| l.max(0.0).sqrt() / (2.0 * std::f64::consts::PI)).collect();
    let f_vacuo: Vec<f64> = used.iter().map(|&i| surf.freqs[i]).collect();
    let f_lim = f_vacuo
        .iter()
        .cloned()
        .fold(0.0, f64::max)
        .min(f_cavity.iter().cloned().fold(0.0, f64::max).max(f64::MIN_POSITIVE));
    let n_valid = f_coupled.iter().filter(|&&f| f <= f_lim).count().max(1).min(f_coupled.len());
    let mut out = Output {
        modes_used: used.clone(),
        f_vacuo,
        f_cavity,
        f_coupled,
        structural_fraction: cm.structural_fraction.clone(),
        n_valid,
        coverage,
        spectra: vec![],
        balance_error: 0.0,
        ndof: space.ndof,
    };
    if cfg.excitation == 0 {
        return Ok(out);
    }
    // frequency response
    let fvec: Vec<C64> = if cfg.excitation == 1 {
        let (iv, dist) = surf
            .nearest_vertex(cfg.force_point)
            .ok_or_else(|| format!("{name}: the structure has no surface vertex"))?;
        if dist > hmin {
            log(format!(
                "{name}: the force acts on the surface vertex {} m from the given force point",
                crate::model::fmt_num(dist)
            ));
        }
        let dl = (cfg.force_dir.iter().map(|v| v * v).sum::<f64>()).sqrt();
        if !(dl > 0.0) {
            return Err(format!("{name}: the force direction must be non-zero"));
        }
        let dir = [cfg.force_dir[0] / dl, cfg.force_dir[1] / dl, cfg.force_dir[2] / dl];
        used.iter()
            .map(|&m| C64::new(cfg.force * (0..3).map(|k| surf.shapes[m][iv][k] * dir[k]).sum::<f64>(), 0.0))
            .collect()
    } else {
        vec![C64::new(0.0, 0.0); used.len()]
    };
    let unit_src: Vec<(u32, f64)> = if cfg.excitation == 2 {
        point_source(&mesh, &space, cfg.src_point)
            .ok_or_else(|| format!("{name}: the source point lies outside the cavity mesh"))?
    } else {
        vec![]
    };
    let drive_proj: Option<Vec<f64>> = if cfg.excitation == 1 {
        let (iv, _) = surf.nearest_vertex(cfg.force_point).unwrap_or((0, 0.0));
        let dl = (cfg.force_dir.iter().map(|v| v * v).sum::<f64>()).sqrt().max(1e-300);
        let dir = [cfg.force_dir[0] / dl, cfg.force_dir[1] / dl, cfg.force_dir[2] / dl];
        Some(used.iter().map(|&m| (0..3).map(|k| surf.shapes[m][iv][k] * dir[k]).sum::<f64>()).collect())
    } else {
        None
    };
    let probe_weights: Vec<Option<Vec<(u32, f64)>>> =
        cfg.probes.iter().map(|&x| point_source(&mesh, &space, x)).collect();
    let plan = cav.prepare_harmonic_sweep(&modes, cfg.eta)?;

    struct FreqSample {
        p_probes: Vec<f64>,
        v_drive: Option<f64>,
        p_in: f64,
        p_st: f64,
        p_fl: f64,
        p_wall: f64,
        p_src: f64,
        err: f64,
    }
    let samples = plan.solve_sweep_map(&cfg.freqs, &fvec, &unit_src, cfg.q_src, cancel, |_, f, r| {
        let w = 2.0 * std::f64::consts::PI * f;
        let p_probes: Vec<f64> = probe_weights
            .iter()
            .map(|pw| {
                pw.as_ref()
                    .map(|wts| wts.iter().map(|&(d, v)| r.p[d as usize] * v).sum::<C64>().norm())
                    .unwrap_or(f64::NAN)
            })
            .collect();
        let v_drive = drive_proj.as_ref().map(|proj| {
            let v: C64 = proj.iter().zip(&r.q).map(|(&c, q)| *q * c).sum::<C64>() * C64::new(0.0, w);
            v.norm()
        });
        let scale = r
            .power_in
            .abs()
            .max(r.power_walls.abs())
            .max(r.power_sources.abs())
            .max(r.power_to_fluid.abs())
            .max(1e-300);
        let err = ((r.power_in - r.power_structure - r.power_to_fluid).abs() / scale)
            .max((r.power_walls - r.power_to_fluid - r.power_sources).abs() / scale);
        FreqSample {
            p_probes,
            v_drive,
            p_in: r.power_in,
            p_st: r.power_structure,
            p_fl: r.power_to_fluid,
            p_wall: r.power_walls,
            p_src: r.power_sources,
            err,
        }
    })?;

    let np = cfg.probes.len();
    let nf = cfg.freqs.len();
    let mut pamp = vec![Vec::with_capacity(nf); np];
    let mut v_drive = Vec::with_capacity(if drive_proj.is_some() { nf } else { 0 });
    let (mut p_in, mut p_fl, mut p_wall, mut p_src, mut p_st) = (
        Vec::with_capacity(nf),
        Vec::with_capacity(nf),
        Vec::with_capacity(nf),
        Vec::with_capacity(nf),
        Vec::with_capacity(nf),
    );
    let mut err = 0.0f64;
    for s in samples {
        for (k, val) in s.p_probes.into_iter().enumerate() {
            pamp[k].push(val);
        }
        if let Some(vd) = s.v_drive {
            v_drive.push(vd);
        }
        err = err.max(s.err);
        p_in.push(s.p_in);
        p_st.push(s.p_st);
        p_fl.push(s.p_fl);
        p_wall.push(s.p_wall);
        p_src.push(s.p_src);
    }
    let mut add = |nm: String, unit: &str, data: Vec<f64>| {
        out.spectra.push(Spectrum { comp: name.clone(), name: nm, unit: unit.into(), freq: cfg.freqs.clone(), data })
    };
    for (k, a) in pamp.into_iter().enumerate() {
        add(format!("SPL at probe {}", k + 1), "dB", a.iter().map(|&x| spl(x)).collect());
        add(format!("pressure amplitude at probe {}", k + 1), "Pa", a);
    }
    if !v_drive.is_empty() {
        add("drive-point velocity amplitude".into(), "m/s", v_drive);
        add("power input (force)".into(), "W", p_in);
        add("power lost in the structure".into(), "W", p_st);
    } else {
        add("source power".into(), "W", p_src);
    }
    add("power into the fluid (interface)".into(), "W", p_fl);
    if cfg.zeta.is_some() {
        add("power absorbed by the walls".into(), "W", p_wall);
    }
    out.balance_error = err;
    Ok(out)
}

/// Runs the cavity `comp_id` on the modal surface of its connected part (Modal study) and writes metrics,
/// curves and spectra into `res`.
pub fn run(
    project: &Project,
    case: usize,
    comp_id: u32,
    surf: &ModalSurface,
    res: &mut CaseResult,
    cancel: &AtomicBool,
    log: &mut dyn FnMut(String),
) -> Result<(), String> {
    let c = project.comp(comp_id).ok_or("the vibroacoustic cavity component is missing")?;
    let p = P { comp: c, project, case };
    let cfg = Config::from_component(&p).map_err(|e| format!("{}: {e}", c.name))?;
    let t0 = std::time::Instant::now();
    let out = analyse(&cfg, surf, cancel, log)
        .map_err(|e| if e.starts_with(&c.name) { e } else { format!("{}: {e}", c.name) })?;
    let name = &cfg.name;
    let fmt = crate::model::fmt_num;
    log(format!(
        "{name}: coupled modes (rigid walls, {} in-vacuo + {} cavity modes{}):",
        out.f_vacuo.len(),
        out.f_cavity.len(),
        if cfg.residual { ", residual flexibility" } else { "" }
    ));
    for i in 0..out.n_valid.min(30) {
        log(format!(
            "  coupled mode {}: {} Hz, {:.0} % structural",
            i + 1,
            fmt(out.f_coupled[i]),
            100.0 * out.structural_fraction[i]
        ));
    }
    if out.n_valid < out.f_coupled.len() {
        log(format!(
            "{name}: {} higher coupled modes lie above the truncation limit (highest in-vacuo or cavity mode) and are not reported",
            out.f_coupled.len() - out.n_valid
        ));
    }
    for i in 0..out.n_valid {
        res.metrics.push((name.clone(), format!("coupled f {}", i + 1), out.f_coupled[i], "Hz".into()));
        res.metrics.push((
            name.clone(),
            format!("structural fraction {}", i + 1),
            out.structural_fraction[i],
            String::new(),
        ));
    }
    for (i, f) in out.f_vacuo.iter().enumerate() {
        res.metrics.push((name.clone(), format!("in vacuo f {}", i + 1), *f, "Hz".into()));
    }
    for (i, f) in out.f_cavity.iter().enumerate().take(10) {
        res.metrics.push((name.clone(), format!("cavity f {} (rigid walls)", i + 1), *f, "Hz".into()));
    }
    res.metrics.push((name.clone(), "interface coverage".into(), out.coverage, String::new()));
    let curve = |nm: &str, y: Vec<f64>| Curve {
        comp: name.clone(),
        name: nm.into(),
        x_name: "mode".into(),
        x_unit: String::new(),
        unit: "Hz".into(),
        x: (1..=y.len()).map(|i| i as f64).collect(),
        y,
        log_x: false,
        log_y: false,
        domain: CurveDomain::Other,
    };
    res.curves.push(curve("coupled natural frequency", out.f_coupled[..out.n_valid].to_vec()));
    res.curves.push(curve("in vacuo natural frequency", out.f_vacuo.clone()));
    if !out.spectra.is_empty() {
        res.metrics.push((name.clone(), "power balance error (relative)".into(), out.balance_error, String::new()));
        if let Some(s) = out.spectra.iter().find(|s| s.name == "SPL at probe 1")
            && let Some((k, v)) =
                s.data.iter().enumerate().filter(|(_, v)| v.is_finite()).max_by(|a, b| a.1.total_cmp(b.1))
        {
            res.metrics.push((name.clone(), "peak SPL at probe 1".into(), *v, "dB".into()));
            res.metrics.push((name.clone(), "peak SPL frequency".into(), s.freq[k], "Hz".into()));
        }
        log(format!(
            "{name}: frequency response at {} frequencies, power balance error {:.1e}",
            cfg.freqs.len(),
            out.balance_error
        ));
        res.spectra.extend(out.spectra);
    }
    log(format!(
        "{name}: vibroacoustic analysis done in {:.2} s ({} pressure DOFs)",
        t0.elapsed().as_secs_f64(),
        out.ndof
    ));
    Ok(())
}

// ------------------------------------------------------------------------------------ model check

/// Model rules of `vibroacoustic_cavity` components.
pub fn validate(project: &Project, out: &mut Vec<Issue>) {
    for c in project.components.iter().filter(|c| is_cavity(&c.kind)) {
        let err = |out: &mut Vec<Issue>, c: &Component, msg: String| {
            out.push(Issue { error: true, comp: Some(c.id), conn: None, msg })
        };
        let wired = project
            .connections
            .iter()
            .filter_map(|k| {
                if k.a.comp == c.id && k.a.interface == "body" {
                    Some(k.b.comp)
                } else if k.b.comp == c.id && k.b.interface == "body" {
                    Some(k.a.comp)
                } else {
                    None
                }
            })
            .collect::<Vec<u32>>();
        if !wired.iter().any(|id| project.comp(*id).is_some_and(|o| o.kind == "fe_shell" || o.kind == "fe_solid")) {
            err(out, c, "the 'body' interface must be wired to the FE shell or solid part that forms the flexible wall of the cavity".into());
        }
        let mut parts: Vec<u32> = wired
            .iter()
            .copied()
            .filter(|id| {
                project
                    .comp(*id)
                    .is_some_and(|o| matches!(o.kind.as_str(), "fe_line" | "fe_shell" | "fe_solid" | "body"))
            })
            .collect();
        parts.sort_unstable();
        parts.dedup();
        if parts.len() > 1 {
            err(out, c, "wire 'body' to a single FE shell or solid part (multiple parts are wired to 'body')".into());
        }
        if project.study.kind != StudyKind::Modal {
            err(out, c, "runs in the Modal study (it couples the in-vacuo modes of the part with the cavity): choose Modal in the Run Setup".into());
        } else if project.study.damped_modal {
            out.push(Issue { error: false, comp: Some(c.id), conn: None, msg: "uses the undamped mode shapes: the damped modal option only changes the reported structural damping".into() });
        }
        let p = P { comp: c, project, case: 0 };
        match Config::from_component(&p) {
            Ok(cfg) => {
                if let Err(e) = cfg.check() {
                    err(out, c, e);
                }
            }
            Err(e) => err(out, c, e),
        }
    }
}
