//! Problem description (serialisable to JSON) and its preparation for assembly:
//! orientation of normals, interface detection between subdomains, assignment of
//! sources to subdomains and point location data.

use crate::geom::{Aabb, Constraint, FaceGeom, V3};
use num_complex::Complex64 as C64;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Dim {
    #[serde(rename = "2D")]
    Two,
    #[serde(rename = "3D")]
    Three,
}

/// Acoustic fluid. A loss factor `eta` gives a complex speed of sound `c (1 + jη)`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Fluid {
    pub c: f64,
    pub rho: f64,
    #[serde(default)]
    pub eta: f64,
}

impl Default for Fluid {
    fn default() -> Self {
        Fluid { c: 340.0, rho: 1.225, eta: 0.0 }
    }
}

impl Fluid {
    pub fn c_complex(&self) -> C64 {
        C64::new(self.c, self.c * self.eta)
    }
}

/// Boundary condition on a face.
///
/// Sign conventions: `Velocity::vn` is the normal velocity of the wall *into the fluid*
/// (positive = the wall pushes the fluid). `Impedance::z` is the normal impedance
/// `p / v_n` with `v_n` the fluid particle velocity *into the wall* (Pluymers 2006, eq. 2.4).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum Bc {
    Rigid,
    Velocity {
        vn: C64,
    },
    Impedance {
        z: C64,
    },
    /// Impedance equal to the characteristic impedance `ρc` (anechoic for normal incidence).
    Absorbing,
    Pressure {
        p: C64,
    },
    /// Interface with a neighbouring subdomain (matched automatically by geometry).
    Interface,
}

impl Bc {
    pub fn label(&self) -> String {
        match self {
            Bc::Rigid => "rigid".into(),
            Bc::Velocity { vn } => format!("velocity {:.3}{:+.3}j m/s", vn.re, vn.im),
            Bc::Impedance { z } => format!("impedance {:.1}{:+.1}j Pa·s/m", z.re, z.im),
            Bc::Absorbing => "absorbing (ρc)".into(),
            Bc::Pressure { p } => format!("pressure {:.3}{:+.3}j Pa", p.re, p.im),
            Bc::Interface => "interface".into(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Face {
    pub geom: FaceGeom,
    pub bc: Bc,
}

/// A bounded, convex acoustic subdomain described by its boundary faces.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Subdomain {
    pub faces: Vec<Face>,
}

/// The unbounded subdomain outside a circular (2D) / spherical (3D) truncation boundary.
/// `faces` lists boundary conditions applied directly on the truncation boundary
/// (e.g. a rigid cylinder); arcs/patches shared with bounded subdomains are detected
/// automatically.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Exterior {
    pub center: [f64; 3],
    pub radius: f64,
    #[serde(default)]
    pub faces: Vec<Face>,
    /// Semi-unbounded subdomain (Bergen 2010, ch. 5): the region only occupies the side
    /// `half · (y − baffle) ≥ 0` (2D) / `half · (z − baffle) ≥ 0` (3D) of the rigid baffle
    /// plane, which must pass through `center`. Only baffle-symmetric wave functions are used.
    #[serde(default)]
    pub half: Option<f64>,
    /// Unbounded subdomains of the same group share one unbounded region: the pressure
    /// there is the superposition of all their outgoing expansions (multi-level WBM,
    /// Bergen 2010, ch. 6). Different groups describe disjoint regions (e.g. both sides of a baffle).
    #[serde(default)]
    pub group: usize,
    /// Whether the incident plane wave is present in this unbounded region.
    #[serde(default = "yes")]
    pub incident: bool,
}

fn yes() -> bool {
    true
}

impl Exterior {
    pub fn new(center: [f64; 3], radius: f64) -> Self {
        Exterior { center, radius, faces: vec![], half: None, group: 0, incident: true }
    }
    pub fn with_faces(mut self, faces: Vec<Face>) -> Self {
        self.faces = faces;
        self
    }
}

/// Rigid, infinite baffle plane `y = offset` (2D) or `z = offset` (3D).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Baffle {
    pub offset: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub enum SourceKind {
    /// `strength` is a volume velocity `Q` [m³/s, 3D] / [m²/s, 2D].
    #[default]
    VolumeVelocity,
    /// `strength` is a pressure amplitude `A`: `p = A e^{−jkr}/r` (3D), `p = A H_0^(2)(kr)` (2D).
    Amplitude,
}

/// Acoustic point (3D) or line (2D) source.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Source {
    pub pos: [f64; 3],
    pub strength: C64,
    #[serde(default)]
    pub kind: SourceKind,
}

/// Incident plane wave `p_inc = amp · e^{−jk d·x}` (travelling along `dir`).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PlaneWave {
    pub dir: [f64; 3],
    pub amp: C64,
}

/// Exact solutions available for validation.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum Analytic {
    RigidCylinder {
        center: [f64; 2],
        a: f64,
    },
    SoftCylinder {
        center: [f64; 2],
        a: f64,
    },
    PulsatingCylinder {
        center: [f64; 2],
        a: f64,
        vn: f64,
    },
    RigidSphere {
        center: [f64; 3],
        a: f64,
    },
    SoftSphere {
        center: [f64; 3],
        a: f64,
    },
    PulsatingSphere {
        center: [f64; 3],
        a: f64,
        vn: f64,
    },
    /// Duct along `x` from `x0`, piston velocity `vn` at `x0`, anechoic termination.
    PlaneWaveDuct {
        x0: f64,
        vn: f64,
    },
    /// Plane wave scattering by a sphere with locally reacting surface impedance `z`.
    ImpedanceSphere {
        center: [f64; 3],
        a: f64,
        z: f64,
    },
    /// Rigid hemisphere on a rigid baffle `z = center.z` (image method on the sphere solution).
    RigidHemisphere {
        center: [f64; 3],
        a: f64,
    },
    /// 2D piston `x0 ≤ x ≤ x1` in a rigid baffle `y = y0`, velocity `vn` (Rayleigh integral).
    BaffledPiston2D {
        x0: f64,
        x1: f64,
        y0: f64,
        vn: f64,
    },
    /// Point source of pressure amplitude `amp` (p = A e^{−jkr}/r) in free field.
    Monopole {
        pos: [f64; 3],
        amp: f64,
    },
}

/// Default solver/visualisation settings bundled with a model.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Defaults {
    pub freq: f64,
    #[serde(default = "default_n")]
    pub n_trunc: f64,
    #[serde(default)]
    pub f_min: f64,
    #[serde(default)]
    pub f_max: f64,
    /// Plot window `[xmin, ymin, xmax, ymax]` (2D) or `[xmin, ymin, zmin, xmax, ymax, zmax]` (3D).
    #[serde(default)]
    pub view: Vec<f64>,
}

fn default_n() -> f64 {
    2.0
}

impl Default for Defaults {
    fn default() -> Self {
        Defaults { freq: 200.0, n_trunc: 2.0, f_min: 20.0, f_max: 500.0, view: vec![] }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Model {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub dim: Dim,
    #[serde(default)]
    pub fluid: Fluid,
    pub subdomains: Vec<Subdomain>,
    #[serde(default)]
    pub exterior: Option<Exterior>,
    /// Additional unbounded subdomains (multi-level / semi-unbounded models).
    #[serde(default)]
    pub exteriors: Vec<Exterior>,
    #[serde(default)]
    pub baffle: Option<Baffle>,
    /// Finite element region of a hybrid FE–WB model (3D, Bergen 2010, ch. 7).
    #[serde(default)]
    pub fe: Option<crate::fe::FeSpec>,
    #[serde(default)]
    pub sources: Vec<Source>,
    #[serde(default)]
    pub incident: Option<PlaneWave>,
    /// Response points for frequency response functions.
    #[serde(default)]
    pub probes: Vec<[f64; 3]>,
    #[serde(default)]
    pub analytic: Option<Analytic>,
    #[serde(default)]
    pub defaults: Defaults,
}

/// Kind of a prepared subdomain.
#[derive(Clone, Debug)]
pub enum SubKind {
    Bounded {
        bbox: Aabb,
    },
    Exterior {
        center: V3,
        radius: f64,
        half: Option<f64>,
        group: usize,
        incident: bool,
    },
    /// Finite element region of a hybrid model.
    Fe,
}

#[derive(Clone, Debug)]
pub struct PSub {
    pub kind: SubKind,
    pub constraints: Vec<Constraint>,
    pub interior: V3,
    /// Smallest boundary feature (non-rigid face or interface) touching the subdomain [m].
    pub feature: f64,
}

/// A face as used during assembly: interfaces appear once (owned by one subdomain).
#[derive(Clone, Debug)]
pub struct PFace {
    pub owner: usize,
    pub neighbor: Option<usize>,
    pub geom: FaceGeom,
    pub bc: Bc,
    /// Negate the geometric normal to obtain the owner's outward normal.
    pub flip: bool,
}

#[derive(Clone)]
pub struct Prepared {
    pub model: Model,
    pub subs: Vec<PSub>,
    pub faces: Vec<PFace>,
    /// Owning subdomain of each source.
    pub source_owner: Vec<usize>,
    /// First unbounded subdomain (if any).
    pub exterior_index: Option<usize>,
    /// All unbounded subdomains.
    pub exteriors: Vec<usize>,
    /// FE region of a hybrid model: subdomain index, mesh, BC per mesh patch and the
    /// unbounded subdomain it couples to.
    pub fe_index: Option<usize>,
    pub fe: Option<std::sync::Arc<crate::fe::FeMesh>>,
    pub fe_bc: Vec<Bc>,
    /// velocity vectors of vibrating FE patches (see `fe::PatchBc::vel`)
    pub fe_vel: Vec<Option<[C64; 3]>>,
    pub fe_exterior: Option<usize>,
    /// symbolic factorizations of the FE matrix, reused from one frequency to the next
    pub fe_cache: std::sync::Arc<crate::sparse::SolverCache>,
}

impl Prepared {
    /// The same prepared model (geometry, FE mesh, solver cache shared) with other boundary
    /// conditions on the FE patches: a frequency sweep whose patch velocities change with
    /// frequency does not rebuild the mesh.
    pub fn with_patches(&self, patches: &[crate::fe::PatchBc]) -> Prepared {
        let mut p = self.clone();
        if let (Some(mesh), Some(spec)) = (&self.fe, p.model.fe.as_mut()) {
            spec.patches = patches.to_vec();
            p.fe_bc = crate::fe::patch_bcs(mesh, spec);
            p.fe_vel = crate::fe::patch_vels(mesh, spec);
        }
        p
    }
}

const TOL: f64 = 1e-7;

impl Model {
    pub fn is_3d(&self) -> bool {
        self.dim == Dim::Three
    }

    /// All unbounded subdomain descriptions (`exterior` followed by `exteriors`).
    pub fn all_exteriors(&self) -> Vec<&Exterior> {
        self.exterior.iter().chain(self.exteriors.iter()).collect()
    }

    /// Index of the coordinate normal to the baffle plane.
    pub fn baffle_axis(&self) -> usize {
        if self.is_3d() { 2 } else { 1 }
    }

    /// Validate and prepare the model for assembly.
    pub fn prepare(&self) -> Result<Prepared, String> {
        let dim3 = self.is_3d();
        let exts = self.all_exteriors();
        if self.subdomains.is_empty() && exts.is_empty() {
            return Err("model has no acoustic subdomains".into());
        }
        let mut subs = Vec::new();
        for (si, sd) in self.subdomains.iter().enumerate() {
            if sd.faces.is_empty() {
                return Err(format!("subdomain {si} has no faces"));
            }
            for f in &sd.faces {
                let ok = match f.geom {
                    FaceGeom::Segment { .. } | FaceGeom::Arc { .. } => !dim3,
                    _ => dim3,
                };
                if !ok {
                    return Err(format!("subdomain {si}: face type does not match model dimension"));
                }
            }
            let mut bbox = Aabb::empty();
            let mut interior = V3::ZERO;
            let mut cnt = 0.0;
            for f in &sd.faces {
                for p in f.geom.sample_points(16) {
                    bbox.add(p);
                }
                for p in f.geom.sample_points(3) {
                    interior = interior + p;
                    cnt += 1.0;
                }
            }
            interior = interior / cnt;
            if !dim3 {
                bbox.min.z = 0.0;
                bbox.max.z = 0.0;
            }
            subs.push(PSub { kind: SubKind::Bounded { bbox }, constraints: vec![], interior, feature: f64::INFINITY });
        }
        let ba = self.baffle_axis();
        let mut ext_idx = Vec::new();
        for (ei, ext) in exts.iter().enumerate() {
            let c = V3::from_arr(ext.center);
            if let Some(h) = ext.half {
                let Some(b) = &self.baffle else {
                    return Err(format!("unbounded subdomain {ei} is semi-unbounded but the model has no baffle"));
                };
                if (c.get(ba) - b.offset).abs() > 1e-9 {
                    return Err(format!("the centre of semi-unbounded subdomain {ei} must lie on the baffle plane"));
                }
                if h == 0.0 {
                    return Err("`half` must be +1 or -1".into());
                }
            }
            let mut constraints = Vec::new();
            for other in &exts {
                if other.group == ext.group {
                    constraints.push(Constraint::OutBall { c: V3::from_arr(other.center), r: other.radius });
                }
            }
            if let (Some(h), Some(b)) = (ext.half, &self.baffle) {
                let mut p = c;
                set_axis(&mut p, ba, b.offset);
                let mut n = V3::ZERO;
                set_axis(&mut n, ba, -h.signum());
                constraints.push(Constraint::Plane { p, n });
            }
            let mut interior = c + V3::new(ext.radius * 2.0, 0.0, 0.0);
            if let Some(h) = ext.half {
                let mut d = V3::ZERO;
                set_axis(&mut d, ba, h.signum() * ext.radius * 2.0);
                interior = c + d;
            }
            ext_idx.push(subs.len());
            subs.push(PSub {
                kind: SubKind::Exterior {
                    center: c,
                    radius: ext.radius,
                    half: ext.half,
                    group: ext.group,
                    incident: ext.incident,
                },
                constraints,
                interior,
                feature: f64::INFINITY,
            });
        }
        let exterior_index = ext_idx.first().copied();

        // FE region (hybrid FE-WB)
        let (mut fe_index, mut fe_mesh, mut fe_bc, mut fe_exterior) = (None, None, vec![], None);
        let mut fe_vel = vec![];
        if let Some(spec) = &self.fe {
            if !dim3 {
                return Err("the hybrid FE-WB region is only available for 3D models".into());
            }
            if self.baffle.is_some() {
                return Err("a baffle cannot be combined with an FE region".into());
            }
            let Some((ei, ext)) = exts.iter().enumerate().find(|(_, e)| e.half.is_none()) else {
                return Err("an FE region needs an unbounded subdomain whose sphere bounds the FE mesh".into());
            };
            let mesh = crate::fe::FeMesh::build(spec, V3::from_arr(ext.center), ext.radius)?;
            fe_bc = crate::fe::patch_bcs(&mesh, spec);
            fe_vel = crate::fe::patch_vels(&mesh, spec);
            fe_exterior = Some(ext_idx[ei]);
            fe_index = Some(subs.len());
            subs.push(PSub {
                kind: SubKind::Fe,
                constraints: vec![],
                interior: V3::from_arr(ext.center),
                feature: f64::INFINITY,
            });
            fe_mesh = Some(std::sync::Arc::new(mesh));
        }

        // Orientation and constraints of bounded subdomain faces.
        let mut flips: Vec<Vec<bool>> = Vec::new();
        for (si, sd) in self.subdomains.iter().enumerate() {
            let interior = subs[si].interior;
            let mut fl = Vec::new();
            for f in &sd.faces {
                let q = f.geom.quadrature(1.0, 0.5);
                let qp = q[q.len() / 2];
                let flip = (qp.pos - interior).dot(qp.normal) < 0.0;
                fl.push(flip);
                let n = if flip { -qp.normal } else { qp.normal };
                let con = match &f.geom {
                    g if g.is_curved() => {
                        let (c, r) = f.geom.sphere().unwrap();
                        Constraint::InBall { c, r }
                    }
                    _ => Constraint::Plane { p: qp.pos, n },
                };
                subs[si].constraints.push(con);
            }
            flips.push(fl);
        }

        // Interface matching.
        let mut faces = Vec::new();
        let mut consumed: Vec<Vec<bool>> = self.subdomains.iter().map(|s| vec![false; s.faces.len()]).collect();
        for (si, sd) in self.subdomains.iter().enumerate() {
            for (fi, f) in sd.faces.iter().enumerate() {
                if consumed[si][fi] {
                    continue;
                }
                if f.bc != Bc::Interface {
                    faces.push(PFace {
                        owner: si,
                        neighbor: None,
                        geom: f.geom.clone(),
                        bc: f.bc.clone(),
                        flip: flips[si][fi],
                    });
                    continue;
                }
                // interface with an unbounded subdomain?
                let mut neighbor = None;
                if let Some((c, r)) = f.geom.sphere() {
                    let mid = f.geom.sample_points(4)[2];
                    for (ei, ext) in exts.iter().enumerate() {
                        let side_ok = match (ext.half, &self.baffle) {
                            (Some(h), Some(b)) => h.signum() * (mid.get(ba) - b.offset) >= -1e-9,
                            _ => true,
                        };
                        if side_ok && c.dist(V3::from_arr(ext.center)) < TOL && (r - ext.radius).abs() < TOL {
                            neighbor = Some(ext_idx[ei]);
                            break;
                        }
                    }
                }
                if neighbor.is_none() {
                    'search: for (sj, sd2) in self.subdomains.iter().enumerate() {
                        if sj == si {
                            continue;
                        }
                        for (fj, f2) in sd2.faces.iter().enumerate() {
                            if f2.bc == Bc::Interface && !consumed[sj][fj] && f.geom.same_as(&f2.geom, 1e-6) {
                                consumed[sj][fj] = true;
                                neighbor = Some(sj);
                                break 'search;
                            }
                        }
                    }
                }
                match neighbor {
                    Some(n) => {
                        consumed[si][fi] = true;
                        faces.push(PFace {
                            owner: si,
                            neighbor: Some(n),
                            geom: f.geom.clone(),
                            bc: Bc::Interface,
                            flip: flips[si][fi],
                        })
                    }
                    None => {
                        let p = f.geom.sample_points(2)[1];
                        return Err(format!(
                            "subdomain {si}, face {fi}: interface without matching neighbour near ({:.3}, {:.3}, {:.3})",
                            p.x, p.y, p.z
                        ));
                    }
                }
            }
        }
        for (ei, ext) in exts.iter().enumerate() {
            let e = ext_idx[ei];
            for f in &ext.faces {
                if f.bc == Bc::Interface {
                    continue;
                }
                faces.push(PFace { owner: e, neighbor: None, geom: f.geom.clone(), bc: f.bc.clone(), flip: true });
            }
            let has_any = fe_exterior == Some(e) || faces.iter().any(|f| f.owner == e || f.neighbor == Some(e));
            if !has_any {
                return Err(format!(
                    "unbounded subdomain {ei} has no boundary (no interfaces and no boundary conditions)"
                ));
            }
        }

        // Geometric feature sizes (used by the geometric truncation rule).
        for f in &faces {
            if f.bc == Bc::Rigid {
                continue;
            }
            let h = f.geom.feature_size();
            subs[f.owner].feature = subs[f.owner].feature.min(h);
            if let Some(n) = f.neighbor {
                subs[n].feature = subs[n].feature.min(h);
            }
        }

        let prep_partial = Prepared {
            model: self.clone(),
            subs,
            faces,
            source_owner: vec![],
            exterior_index,
            exteriors: ext_idx,
            fe_index,
            fe: fe_mesh,
            fe_bc,
            fe_vel,
            fe_cache: Default::default(),
            fe_exterior,
        };
        let mut source_owner = Vec::new();
        for (i, s) in self.sources.iter().enumerate() {
            let p = V3::from_arr(s.pos);
            match prep_partial.locate(p) {
                Some(o) => source_owner.push(o),
                None => return Err(format!("source {i} at {:?} does not lie inside the fluid", s.pos)),
            }
        }
        Ok(Prepared { source_owner, ..prep_partial })
    }
}

pub fn set_axis(v: &mut V3, axis: usize, val: f64) {
    match axis {
        0 => v.x = val,
        1 => v.y = val,
        _ => v.z = val,
    }
}

impl Prepared {
    /// Index of the subdomain containing `p` (bounded subdomains have priority).
    pub fn locate(&self, p: V3) -> Option<usize> {
        let tol = 1e-9;
        for (i, s) in self.subs.iter().enumerate() {
            match &s.kind {
                SubKind::Fe => {
                    if let Some(mesh) = &self.fe
                        && p.dist(mesh.center) <= mesh.radius
                    {
                        return mesh.locate(p).map(|_| i);
                    }
                }
                _ => {
                    if s.constraints.iter().all(|c| c.satisfied(p, tol)) {
                        return Some(i);
                    }
                }
            }
        }
        None
    }

    pub fn is_3d(&self) -> bool {
        self.model.is_3d()
    }

    pub fn is_exterior(&self, s: usize) -> bool {
        matches!(self.subs[s].kind, SubKind::Exterior { .. })
    }

    /// Unbounded subdomains sharing the region of exterior `s` (itself included).
    pub fn group_members(&self, s: usize) -> Vec<usize> {
        match &self.subs[s].kind {
            SubKind::Exterior { group, .. } => self
                .exteriors
                .iter()
                .copied()
                .filter(|&e| matches!(&self.subs[e].kind, SubKind::Exterior { group: g, .. } if g == group))
                .collect(),
            _ => vec![s],
        }
    }

    /// Whether the incident wave is part of the particular solution of subdomain `s`.
    pub fn has_incident(&self, s: usize) -> bool {
        match &self.subs[s].kind {
            SubKind::Exterior { incident, .. } => *incident,
            _ => true,
        }
    }

    /// Mirror a point in the baffle plane.
    pub fn mirror(&self, p: V3) -> Option<V3> {
        let b = self.model.baffle.as_ref()?;
        let a = self.model.baffle_axis();
        let mut q = p;
        set_axis(&mut q, a, 2.0 * b.offset - p.get(a));
        Some(q)
    }

    /// Bounding box of all geometry (truncation boundaries included).
    pub fn extent(&self) -> Aabb {
        let mut bb = Aabb::empty();
        for sd in &self.model.subdomains {
            for f in &sd.faces {
                for p in f.geom.sample_points(8) {
                    bb.add(p);
                }
            }
        }
        for ext in self.model.all_exteriors() {
            let c = V3::from_arr(ext.center);
            let r = ext.radius;
            bb.add(c - V3::new(r, r, if self.is_3d() { r } else { 0.0 }));
            bb.add(c + V3::new(r, r, if self.is_3d() { r } else { 0.0 }));
        }
        bb
    }
}
