//! Flow-field results of the CFD domains for the CFD result view: one plane of every domain (the 2D
//! lattice, or the output plane of a 3D one), box-filtered to a few hundred pixels, stored at the
//! result frames of the study.
//!
//! Saved results store every plane of a frame compactly (see [`packed`]): quantized to 16 bits over the plane's
//! range, delta-coded along the rows and base64-encoded, which gzip (the .ompr file) compresses well. Older results
//! with plain number arrays still load.

use serde::{Deserialize, Serialize};

/// All CFD domains of a case.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CfdViz {
    pub domains: Vec<DomainViz>,
}

/// Optical appearance preset for free-surface liquids (VOF LBM and SPH domains) across 2D, 3D raster, and path-traced viewers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LiquidAppearance {
    /// Pure clear water (IOR 1.333, Pope & Fry 1997 absorption)
    #[default]
    Water,
    /// Deep coastal / ocean water (stronger teal-sapphire absorption)
    Ocean,
    /// Amber lubricating / gearbox / hydraulic oil (IOR 1.47)
    Oil,
    /// Ethylene-glycol / radiator coolant (translucent emerald-teal, IOR 1.38)
    Coolant,
    /// Cryogenic liquid (LOX / LH2 / LN2, pale ice-blue, IOR 1.22)
    Cryogenic,
    /// Viscous golden honey / polymer melt (IOR 1.49)
    Honey,
    /// Reflective liquid metal (mercury / GaInSn, high Fresnel reflectance)
    LiquidMetal,
}

impl LiquidAppearance {
    pub const ALL: [LiquidAppearance; 7] = [
        LiquidAppearance::Water,
        LiquidAppearance::Ocean,
        LiquidAppearance::Oil,
        LiquidAppearance::Coolant,
        LiquidAppearance::Cryogenic,
        LiquidAppearance::Honey,
        LiquidAppearance::LiquidMetal,
    ];

    pub fn label(self) -> &'static str {
        match self {
            LiquidAppearance::Water => "Clear Water",
            LiquidAppearance::Ocean => "Deep Water / Ocean",
            LiquidAppearance::Oil => "Gearbox / Hydraulic Oil",
            LiquidAppearance::Coolant => "Coolant (Glycol)",
            LiquidAppearance::Cryogenic => "Cryogenic (LOX/LN2)",
            LiquidAppearance::Honey => "Viscous Amber / Honey",
            LiquidAppearance::LiquidMetal => "Liquid Metal",
        }
    }

    /// Physical index of refraction.
    pub fn ior(self) -> f32 {
        match self {
            LiquidAppearance::Water => 1.333,
            LiquidAppearance::Ocean => 1.338,
            LiquidAppearance::Oil => 1.47,
            LiquidAppearance::Coolant => 1.38,
            LiquidAppearance::Cryogenic => 1.22,
            LiquidAppearance::Honey => 1.49,
            LiquidAppearance::LiquidMetal => 2.1,
        }
    }

    /// Beer-Lambert linear RGB absorption coefficients [1/m] for path tracing.
    pub fn absorption(self) -> [f32; 3] {
        match self {
            LiquidAppearance::Water => [0.30, 0.0565, 0.0137],
            LiquidAppearance::Ocean => [0.95, 0.24, 0.08],
            LiquidAppearance::Oil => [0.35, 1.45, 5.20],
            LiquidAppearance::Coolant => [2.20, 0.18, 0.65],
            LiquidAppearance::Cryogenic => [0.45, 0.14, 0.04],
            LiquidAppearance::Honey => [0.55, 2.20, 8.50],
            LiquidAppearance::LiquidMetal => [12.0, 11.5, 11.0],
        }
    }

    /// Shallow / near-surface sRGB tint (0..1) for real-time 2D/3D liquid shading.
    pub fn shallow_rgb(self) -> [f32; 3] {
        match self {
            LiquidAppearance::Water => [0.30, 0.78, 0.94],
            LiquidAppearance::Ocean => [0.10, 0.64, 0.76],
            LiquidAppearance::Oil => [0.92, 0.66, 0.16],
            LiquidAppearance::Coolant => [0.18, 0.86, 0.60],
            LiquidAppearance::Cryogenic => [0.68, 0.88, 0.99],
            LiquidAppearance::Honey => [0.95, 0.64, 0.10],
            LiquidAppearance::LiquidMetal => [0.78, 0.82, 0.86],
        }
    }

    /// Deep / bulk sRGB tint (0..1) for Beer-Lambert depth shading.
    pub fn deep_rgb(self) -> [f32; 3] {
        match self {
            LiquidAppearance::Water => [0.05, 0.30, 0.58],
            LiquidAppearance::Ocean => [0.02, 0.16, 0.36],
            LiquidAppearance::Oil => [0.44, 0.22, 0.02],
            LiquidAppearance::Coolant => [0.04, 0.38, 0.28],
            LiquidAppearance::Cryogenic => [0.22, 0.50, 0.78],
            LiquidAppearance::Honey => [0.52, 0.24, 0.02],
            LiquidAppearance::LiquidMetal => [0.42, 0.46, 0.52],
        }
    }

    /// Foam / crest highlight sRGB color (0..1).
    pub fn foam_rgb(self) -> [f32; 3] {
        match self {
            LiquidAppearance::Oil | LiquidAppearance::Honey => [0.99, 0.91, 0.72],
            LiquidAppearance::Coolant => [0.85, 0.99, 0.93],
            LiquidAppearance::LiquidMetal => [0.96, 0.98, 1.00],
            _ => [0.93, 0.97, 1.00],
        }
    }

    /// Normal-incidence translucency alpha (0..1); grazing angles increase toward opaque via Fresnel.
    pub fn base_alpha(self) -> f32 {
        match self {
            LiquidAppearance::Water => 0.44,
            LiquidAppearance::Ocean => 0.62,
            LiquidAppearance::Oil => 0.68,
            LiquidAppearance::Coolant => 0.58,
            LiquidAppearance::Cryogenic => 0.42,
            LiquidAppearance::Honey => 0.76,
            LiquidAppearance::LiquidMetal => 0.96,
        }
    }

    /// Surface GGX roughness (0..1).
    pub fn roughness(self) -> f32 {
        match self {
            LiquidAppearance::Water | LiquidAppearance::Cryogenic => 0.05,
            LiquidAppearance::Ocean | LiquidAppearance::Coolant => 0.07,
            LiquidAppearance::Oil => 0.09,
            LiquidAppearance::Honey => 0.12,
            LiquidAppearance::LiquidMetal => 0.06,
        }
    }

    /// Metallic factor (0 for dielectrics, 0.95 for liquid metal).
    pub fn metallic(self) -> f32 {
        if matches!(self, LiquidAppearance::LiquidMetal) { 0.95 } else { 0.0 }
    }

    /// Infer appearance preset from a fluid preset label.
    pub fn from_fluid_name(name: &str) -> LiquidAppearance {
        let s = name.to_ascii_lowercase();
        if s.contains("oil") || s.contains("sae") || s.contains("lubric") || s.contains("hydraulic") {
            LiquidAppearance::Oil
        } else if s.contains("glycol") || s.contains("coolant") {
            LiquidAppearance::Coolant
        } else if s.contains("lox")
            || s.contains("ln2")
            || s.contains("lh2")
            || s.contains("cryo")
            || s.contains("oxygen")
        {
            LiquidAppearance::Cryogenic
        } else if s.contains("honey") || s.contains("viscous") || s.contains("glycerin") {
            LiquidAppearance::Honey
        } else if s.contains("mercury") || s.contains("galinstan") || s.contains("gainsn") || s.contains("metal") {
            LiquidAppearance::LiquidMetal
        } else if s.contains("sea") || s.contains("ocean") {
            LiquidAppearance::Ocean
        } else {
            LiquidAppearance::Water
        }
    }
}

/// One domain: its plane, lattice data and the field frames.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct DomainViz {
    pub comp: String,
    pub dim3: bool,
    pub thermal: bool,
    /// description of the plane, e.g. "x–z plane at y = 0 m"
    pub plane: String,
    /// world axes of the plane (0 x, 1 y, 2 z): horizontal, vertical, normal
    pub axes: [usize; 3],
    /// size of the plane [m] (horizontal, vertical)
    pub extent: [f64; 2],
    /// lattice cells, cell size [m], LBM time step [s], reference speed [m/s]
    pub cells: [usize; 3],
    pub dx: f64,
    pub dt: f64,
    pub u_ref: f64,
    /// names of the objects (bodies, rotors, probes) wired to the domain
    pub objects: Vec<String>,
    /// probe positions in plane coordinates (from the lower-left corner) [m] with their names
    pub probes: Vec<(String, [f64; 2])>,
    pub frames: Vec<FieldFrame>,
    /// size of the box [m] (a 2D lattice: one cell deep); zero in results from before the 3D view of the domains
    #[serde(default)]
    pub size: [f64; 3],
    /// distance of the output plane from the box's lower corner along the plane normal [m]
    #[serde(default)]
    pub plane_at: f64,
    /// probes for the 3D view: positions relative to the box's lower corner (they move with the box)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub probes3: Vec<ProbeViz>,
    /// bodies and rotors of the domain for the 3D view (the poses are in the frames)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shapes: Vec<ObjViz>,
    /// FE surfaces of the detailed coupling whose surface pressure the frames carry (`FieldFrame::surf_p`)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub surfs: Vec<SurfViz>,
    /// scalar fields beyond the flow quantities (chemistry: species mass / mole fractions, heat release rate, mixture
    /// temperature, VOF fill fraction φ, ...): name and unit of every field, in the order of `FieldFrame::extra` / `VolFrame::extra`
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extras: Vec<ExtraMeta>,
    /// whether free-surface VOF or SPH liquid tracking was active on this domain
    #[serde(default)]
    pub free_surface: bool,
    /// optical appearance preset for rendering free-surface liquids in 2D, 3D raster and path-traced views
    #[serde(default)]
    pub liquid_style: LiquidAppearance,
    /// whether this domain was simulated by the meshless SPH solver (vs. lattice Boltzmann)
    #[serde(default)]
    pub is_sph: bool,
    /// Cartesian sub-domains emitted on `START` (world-meter bounds `[lo, hi]`)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub subdomains: Vec<SubdomainViz>,
    /// Lagrangian particle sets attached to this domain
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub part_sets: Vec<PartSetViz>,
}

/// One sub-domain partition reported on `START` (bounds in world meters from `dom.lo + offset * dx`).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SubdomainViz {
    pub sid: u32,
    pub device_id: i32,
    pub runtime: String,
    pub lo: [f64; 3],
    pub hi: [f64; 3],
}

/// Metadata of one Lagrangian particle set of a domain.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PartSetViz {
    pub comp: String,
    pub id: u16,
    pub coupled: bool,
    /// particle diameter [m] (0: not recorded, results from before it was stored)
    #[serde(default)]
    pub diameter: f64,
    /// particle density [kg/m³]
    #[serde(default)]
    pub density: f64,
    /// true for SPH fluid particles (rendered with liquid shading / surface reconstruction)
    #[serde(default)]
    pub is_liquid: bool,
}

/// Active particle positions [m, world] and velocities [m/s, world] of one set at a [`FieldFrame`].
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct PartFrame {
    pub set_id: u16,
    pub pos: Vec<[f32; 3]>,
    pub vel: Vec<[f32; 3]>,
    /// optional per-particle gauge pressure [Pa] (SPH fluid particles)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pressure: Vec<f32>,
    /// optional per-particle temperature [K] (thermal SPH fluid particles)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub temp: Vec<f32>,
    /// optional per-particle surface / splash indicator in [0, 1] (0 = bulk interior, 1 = free-surface crest / isolated spray)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub splash: Vec<f32>,
    /// Effective spacing represented by each exported particle [m] when strided/subsampled (0 = use PartSetViz.diameter).
    #[serde(default)]
    pub eff_dx: f32,
}

/// Name, unit and grouping of an extra scalar field of a domain (see [`DomainViz::extras`]).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ExtraMeta {
    /// shown name, e.g. "Y_CH4" or "heat release rate"
    pub name: String,
    pub unit: String,
    /// heading of the field list in the viewers, e.g. "Chemistry"
    #[serde(default)]
    pub group: String,
    /// takes both signs (diverging color map, symmetric range)
    #[serde(default)]
    pub signed: bool,
}

/// One extra scalar plane of a [`FieldFrame`] (`w × h`, like the flow planes).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ExtraPlane {
    #[serde(with = "packed")]
    pub v: Vec<f32>,
}

/// An FE surface of the detailed fluid–structure coupling: the component and the global FE node ids of its nodes.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SurfViz {
    pub comp: String,
    pub nodes: Vec<i32>,
}

/// Surface pressure of the nodes of a [`SurfViz`] in a frame [Pa] (shells: the pressure difference across them).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct SurfFrame {
    #[serde(with = "packed")]
    pub p: Vec<f32>,
}

/// A probe of a domain in the 3D view.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ProbeViz {
    pub comp: String,
    pub id: u32,
    /// position relative to the box's lower corner [m]
    pub rel: [f64; 3],
}

/// What an object of a domain is drawn as.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ObjKind {
    /// immersed body (its surface; none when it takes the shape of the Chrono body it is wired to)
    #[default]
    Body,
    /// propeller with resolved blades (its surface)
    Rotor,
    /// actuator disk: hub, rotor disk and blade lines
    Disk,
}

/// Geometry of a body or rotor of a domain, in object-local coordinates [m] (a rotor spins about its local z).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ObjViz {
    pub comp: String,
    pub id: u32,
    pub kind: ObjKind,
    /// closed surface (welded); a 2D outline extruded across the plane
    pub surf: Option<crate::assemble::TriSurf>,
    /// rotors: tip and hub radius [m], blade count
    #[serde(default)]
    pub radius: f64,
    #[serde(default)]
    pub hub: f64,
    #[serde(default)]
    pub blades: usize,
    /// rigid body (snapshot index) whose own visual is the object's surface (`surf` is then None)
    #[serde(default)]
    pub body: Option<i32>,
    /// FE nodes (global ids) of a coupled flexible part, whose mesh is the object's surface
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub nodes: Vec<i32>,
}

/// Indexed surface of a triangle soup: corners closer than 1e-6 of the mesh size share a vertex
/// (smooth shading across the faces of curved surfaces).
pub fn weld(m: &[[[f64; 3]; 3]]) -> crate::assemble::TriSurf {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in m.iter().flatten() {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let ext = (0..3).map(|k| hi[k] - lo[k]).fold(0.0f64, f64::max).max(1e-12);
    let q = 1e6 / ext;
    let mut index: std::collections::HashMap<[i64; 3], u32> = Default::default();
    let mut verts: Vec<[f32; 3]> = vec![];
    let tris = m
        .iter()
        .map(|t| {
            t.map(|p| {
                let key = [0, 1, 2].map(|k| ((p[k] - lo[k]) * q).round() as i64);
                *index.entry(key).or_insert_with(|| {
                    verts.push([p[0] as f32, p[1] as f32, p[2] as f32]);
                    verts.len() as u32 - 1
                })
            })
        })
        .collect();
    crate::assemble::TriSurf { verts, tris }
}

/// One field frame: `w × h` pixels, row-major from the lower-left corner (row = vertical axis).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct FieldFrame {
    pub t: f64,
    pub w: usize,
    pub h: usize,
    /// world position of the plane's lower-left corner (horizontal, vertical) [m] (moves with a followed body)
    pub origin: [f64; 2],
    /// velocity along the horizontal / vertical / normal axis of the plane [m/s] (absolute frame; `un` empty in 2D)
    #[serde(with = "packed")]
    pub ua: Vec<f32>,
    #[serde(with = "packed")]
    pub ub: Vec<f32>,
    #[serde(default, with = "packed", skip_serializing_if = "Vec::is_empty")]
    pub un: Vec<f32>,
    /// gauge pressure [Pa]
    #[serde(with = "packed")]
    pub p: Vec<f32>,
    /// temperature [K] (empty without heat transfer)
    #[serde(default, with = "packed", skip_serializing_if = "Vec::is_empty")]
    pub temp: Vec<f32>,
    /// solid fraction 0 … 255
    #[serde(with = "packed_u8")]
    pub solid: Vec<u8>,
    /// world position of the box's lower corner along the plane normal [m] (with `origin`: the whole corner)
    #[serde(default)]
    pub lo_n: f64,
    /// pose of every object of `DomainViz::shapes`: position (3) and orientation quaternion w, x, y, z (4)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub poses: Vec<[f32; 7]>,
    /// surface pressure of every surface of `DomainViz::surfs`
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub surf_p: Vec<SurfFrame>,
    /// the whole box at a coarser resolution (3D domains with a volume output)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vol: Option<Box<VolFrame>>,
    /// extra scalar planes, one per entry of `DomainViz::extras` (empty without them)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra: Vec<ExtraPlane>,
    /// active particle states per `PartSetViz` at this frame
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub particles: Vec<PartFrame>,
}

/// The fluid box of a frame box-filtered to `n` blocks (index (k·n[1] + j)·n[0] + i, block centers at
/// lo + (i + ½, j + ½, k + ½)·size/n): absolute velocity [m/s], gauge pressure [Pa], temperature [K] (empty
/// without heat transfer), solid fraction 0 … 255.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct VolFrame {
    pub n: [usize; 3],
    pub ux: QField,
    pub uy: QField,
    pub uz: QField,
    pub p: QField,
    #[serde(default, skip_serializing_if = "QField::is_empty")]
    pub temp: QField,
    #[serde(with = "packed_u8")]
    pub solid: Vec<u8>,
    /// extra scalar fields, one per entry of `DomainViz::extras` (empty without them)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra: Vec<QField>,
}

/// Values quantized to 16 bits over [lo, hi], kept so in memory (a volume per frame stays small); serde form as
/// [`packed`] (`{ "lo", "hi", "q" }`, delta-coded base64).
#[derive(Clone, Debug, Default)]
pub struct QField {
    pub lo: f32,
    pub hi: f32,
    pub q: Vec<u16>,
}

impl QField {
    pub fn new(v: &[f32]) -> QField {
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for x in v.iter().filter(|x| x.is_finite()) {
            lo = lo.min(*x);
            hi = hi.max(*x);
        }
        if !lo.is_finite() {
            (lo, hi) = (0.0, 0.0);
        }
        let span = hi - lo;
        let q = v
            .iter()
            .map(|x| {
                if span > 0.0 && x.is_finite() {
                    (((x - lo) / span) * 65535.0).round().clamp(0.0, 65535.0) as u16
                } else {
                    0
                }
            })
            .collect();
        QField { lo, hi, q }
    }
    pub fn len(&self) -> usize {
        self.q.len()
    }
    pub fn is_empty(&self) -> bool {
        self.q.is_empty()
    }
    #[inline]
    pub fn get(&self, i: usize) -> f32 {
        self.lo + self.q[i] as f32 * ((self.hi - self.lo) / 65535.0)
    }
    pub fn decode(&self) -> Vec<f32> {
        let s = (self.hi - self.lo) / 65535.0;
        if self.q.len() > 1 << 16 {
            use rayon::prelude::*;
            return self.q.par_iter().map(|q| self.lo + *q as f32 * s).collect();
        }
        self.q.iter().map(|q| self.lo + *q as f32 * s).collect()
    }
}

impl Serialize for QField {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut bytes = Vec::with_capacity(2 * self.q.len());
        let mut prev = 0u16;
        for q in &self.q {
            bytes.extend_from_slice(&q.wrapping_sub(prev).to_le_bytes());
            prev = *q;
        }
        let mut st = s.serialize_struct("QField", 3)?;
        st.serialize_field("lo", &self.lo)?;
        st.serialize_field("hi", &self.hi)?;
        st.serialize_field("q", &crate::model::base64_encode(&bytes))?;
        st.end()
    }
}

impl<'de> Deserialize<'de> for QField {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<QField, D::Error> {
        #[derive(Deserialize)]
        struct Q {
            lo: f32,
            hi: f32,
            q: String,
        }
        let q = Q::deserialize(d)?;
        let bytes =
            crate::model::base64_decode(&q.q).ok_or_else(|| serde::de::Error::custom("bad base64 in a CFD volume"))?;
        let mut prev = 0u16;
        let v = bytes
            .chunks_exact(2)
            .map(|b| {
                prev = prev.wrapping_add(u16::from_le_bytes([b[0], b[1]]));
                prev
            })
            .collect();
        Ok(QField { lo: q.lo, hi: q.hi, q: v })
    }
}

impl FieldFrame {
    /// World position of the box's lower corner in this frame.
    pub fn lo(&self, axes: [usize; 3]) -> [f64; 3] {
        let mut lo = [0.0; 3];
        lo[axes[0]] = self.origin[0];
        lo[axes[1]] = self.origin[1];
        lo[axes[2]] = self.lo_n;
        lo
    }

    /// Vorticity normal to the plane [1/s] (central differences, one-sided at the border).
    pub fn vorticity(&self, extent: [f64; 2]) -> Vec<f32> {
        let (w, h) = (self.w, self.h);
        if w < 2 || h < 2 || self.ua.len() != w * h {
            return vec![0.0; w * h];
        }
        let (dxp, dyp) = (extent[0] / w as f64, extent[1] / h as f64);
        let at = |v: &[f32], i: usize, j: usize| v[j * w + i] as f64;
        let mut o = vec![0.0f32; w * h];
        for j in 0..h {
            for i in 0..w {
                let (i0, i1) = (i.saturating_sub(1), (i + 1).min(w - 1));
                let (j0, j1) = (j.saturating_sub(1), (j + 1).min(h - 1));
                let dvdx = (at(&self.ub, i1, j) - at(&self.ub, i0, j)) / ((i1 - i0) as f64 * dxp);
                let dudy = (at(&self.ua, i, j1) - at(&self.ua, i, j0)) / ((j1 - j0) as f64 * dyp);
                o[j * w + i] = (dvdx - dudy) as f32;
            }
        }
        o
    }

    /// Speed in the plane and normal to it [m/s].
    pub fn speed(&self) -> Vec<f32> {
        if self.un.len() != self.ua.len() {
            return self.ua.iter().zip(&self.ub).map(|(a, b)| a.hypot(*b)).collect();
        }
        self.ua.iter().zip(&self.ub).zip(&self.un).map(|((a, b), c)| (a * a + b * b + c * c).sqrt()).collect()
    }

    /// Velocity normal to the plane (zeros when not stored: 2D).
    pub fn normal(&self) -> Vec<f32> {
        if self.un.len() == self.ua.len() { self.un.clone() } else { vec![0.0; self.ua.len()] }
    }
}

/// Horizontal and vertical world axes of a plane with the normal axis `normal` (0 x, 1 y, 2 z): the convention of the
/// helper's output plane (normal z: (x, y), normal y: (x, z), normal x: (y, z)).
pub fn plane_axes(normal: usize) -> (usize, usize) {
    match normal {
        2 => (0, 1),
        1 => (0, 2),
        _ => (1, 2),
    }
}

/// Trilinear value of a field on `n` blocks at the (fractional) block coordinates `g` (block centers at the integers),
/// clamped at the border.
fn trilinear(v: &[f32], n: [usize; 3], g: [f64; 3]) -> f32 {
    let mut i0 = [0usize; 3];
    let mut i1 = [0usize; 3];
    let mut f = [0.0f32; 3];
    for k in 0..3 {
        let x = if g[k].is_finite() { g[k].clamp(0.0, (n[k] - 1) as f64) } else { 0.0 };
        let i = x.floor() as usize;
        i0[k] = i.min(n[k] - 1);
        i1[k] = (i + 1).min(n[k] - 1);
        f[k] = (x - i as f64) as f32;
    }
    let at = |i: usize, j: usize, k: usize| v[(k * n[1] + j) * n[0] + i];
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let x00 = lerp(at(i0[0], i0[1], i0[2]), at(i1[0], i0[1], i0[2]), f[0]);
    let x10 = lerp(at(i0[0], i1[1], i0[2]), at(i1[0], i1[1], i0[2]), f[0]);
    let x01 = lerp(at(i0[0], i0[1], i1[2]), at(i1[0], i0[1], i1[2]), f[0]);
    let x11 = lerp(at(i0[0], i1[1], i1[2]), at(i1[0], i1[1], i1[2]), f[0]);
    lerp(lerp(x00, x10, f[1]), lerp(x01, x11, f[1]), f[2])
}

impl DomainViz {
    /// This domain as seen through the plane normal to the world axis `normal` at the fraction `pos` (0 … 1) of the
    /// box along it: the geometry (axes, extent, description, probes) of a plane cut by [`FieldFrame::cut_plane`]; the
    /// frames, shapes and surfaces are left out (the caller keeps them in the original).
    pub fn plane_view(&self, normal: usize, pos: f64) -> DomainViz {
        let (ha, va) = plane_axes(normal);
        let ax = ["x", "y", "z"];
        let at = pos.clamp(0.0, 1.0) * self.size[normal];
        DomainViz {
            comp: self.comp.clone(),
            dim3: self.dim3,
            thermal: self.thermal,
            plane: format!(
                "{}–{} plane at {} = {} m from the lower face",
                ax[ha],
                ax[va],
                ax[normal],
                crate::model::fmt_num(at)
            ),
            axes: [ha, va, normal],
            extent: [self.size[ha], self.size[va]],
            cells: self.cells,
            dx: self.dx,
            dt: self.dt,
            u_ref: self.u_ref,
            objects: self.objects.clone(),
            probes: self.probes3.iter().map(|p| (p.comp.clone(), [p.rel[ha], p.rel[va]])).collect(),
            frames: vec![],
            size: self.size,
            plane_at: at,
            extras: self.extras.clone(),
            free_surface: self.free_surface,
            liquid_style: self.liquid_style,
            is_sph: self.is_sph,
            subdomains: self.subdomains.clone(),
            part_sets: self.part_sets.clone(),
            ..Default::default()
        }
    }
}

impl FieldFrame {
    /// The plane normal to the world axis `normal` at the fraction `pos` (0 … 1) of the box, cut from the volume of
    /// this frame by trilinear interpolation (None: the frame has no volume). `size` is the box size [m]. The plane
    /// has about four pixels per block along its longer side (at most 320); `un` is the velocity normal to it.
    pub fn cut_plane(&self, size: [f64; 3], axes: [usize; 3], normal: usize, pos: f64) -> Option<FieldFrame> {
        let vol = self.vol.as_ref()?;
        let n = vol.n;
        let nb = n[0] * n[1] * n[2];
        if nb == 0
            || vol.ux.len() != nb
            || vol.uy.len() != nb
            || vol.uz.len() != nb
            || vol.p.len() != nb
            || vol.solid.len() != nb
            || size.iter().any(|s| !(*s > 0.0))
        {
            return None;
        }
        let (ha, va) = plane_axes(normal);
        let lo = self.lo(axes);
        let big = n[ha].max(n[va]);
        let px = (4 * big).clamp(64, 320) as f64;
        let longer = size[ha].max(size[va]);
        let w = ((px * size[ha] / longer).round() as usize).max(2);
        let h = ((px * size[va] / longer).round() as usize).max(2);
        let at = pos.clamp(0.0, 1.0);
        let gn = at * n[normal] as f64 - 0.5;
        let fields: [Vec<f32>; 4] = [vol.ux.decode(), vol.uy.decode(), vol.uz.decode(), vol.p.decode()];
        let temp = if vol.temp.len() == nb { vol.temp.decode() } else { vec![] };
        let solid: Vec<f32> = vol.solid.iter().map(|s| *s as f32).collect();
        let extra: Vec<Vec<f32>> = vol.extra.iter().map(|q| if q.len() == nb { q.decode() } else { vec![] }).collect();
        let mut o = FieldFrame {
            t: self.t,
            w,
            h,
            origin: [lo[ha], lo[va]],
            lo_n: lo[normal],
            poses: self.poses.clone(),
            surf_p: self.surf_p.clone(),
            particles: self.particles.clone(),
            ..Default::default()
        };
        for f in [&mut o.ua, &mut o.ub, &mut o.un, &mut o.p] {
            f.reserve(w * h);
        }
        if !temp.is_empty() {
            o.temp.reserve(w * h);
        }
        o.solid.reserve(w * h);
        let mut ex: Vec<Vec<f32>> = extra.iter().map(|_| Vec::with_capacity(w * h)).collect();
        for j in 0..h {
            for i in 0..w {
                let mut g = [0.0; 3];
                g[ha] = (i as f64 + 0.5) / w as f64 * n[ha] as f64 - 0.5;
                g[va] = (j as f64 + 0.5) / h as f64 * n[va] as f64 - 0.5;
                g[normal] = gn;
                o.ua.push(trilinear(&fields[ha], n, g));
                o.ub.push(trilinear(&fields[va], n, g));
                o.un.push(trilinear(&fields[normal], n, g));
                o.p.push(trilinear(&fields[3], n, g));
                if !temp.is_empty() {
                    o.temp.push(trilinear(&temp, n, g));
                }
                o.solid.push(trilinear(&solid, n, g).round().clamp(0.0, 255.0) as u8);
                for (e, v) in ex.iter_mut().zip(&extra) {
                    e.push(if v.is_empty() { f32::NAN } else { trilinear(v, n, g) });
                }
            }
        }
        o.extra = ex.into_iter().map(|v| ExtraPlane { v }).collect();
        Some(o)
    }
}

/// Serde form of an `f32` plane: `{ "lo", "hi", "q" }` with `q` the base64 of the little-endian u16 values
/// round((x − lo)/(hi − lo)·65535), each stored as the (wrapping) difference to its predecessor. Reads plain
/// number arrays (`null` = NaN) as well.
pub mod packed {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    #[derive(Serialize, Deserialize)]
    struct Q {
        lo: f32,
        hi: f32,
        q: String,
    }

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Any {
        Q(Q),
        Plain(Vec<Option<f32>>),
    }

    pub fn encode(v: &[f32]) -> (f32, f32, String) {
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for x in v.iter().filter(|x| x.is_finite()) {
            lo = lo.min(*x);
            hi = hi.max(*x);
        }
        if !lo.is_finite() {
            (lo, hi) = (0.0, 0.0);
        }
        let span = hi - lo;
        let mut bytes = Vec::with_capacity(2 * v.len());
        let mut prev = 0u16;
        for x in v {
            let q = if span > 0.0 && x.is_finite() {
                (((x - lo) / span) * 65535.0).round().clamp(0.0, 65535.0) as u16
            } else {
                0
            };
            bytes.extend_from_slice(&q.wrapping_sub(prev).to_le_bytes());
            prev = q;
        }
        (lo, hi, crate::model::base64_encode(&bytes))
    }

    pub fn decode(lo: f32, hi: f32, q: &str) -> Option<Vec<f32>> {
        let bytes = crate::model::base64_decode(q)?;
        let mut prev = 0u16;
        let s = (hi - lo) / 65535.0;
        Some(
            bytes
                .chunks_exact(2)
                .map(|b| {
                    prev = prev.wrapping_add(u16::from_le_bytes([b[0], b[1]]));
                    lo + prev as f32 * s
                })
                .collect(),
        )
    }

    pub fn serialize<S: Serializer>(v: &[f32], s: S) -> Result<S::Ok, S::Error> {
        let (lo, hi, q) = encode(v);
        Q { lo, hi, q }.serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<f32>, D::Error> {
        match Any::deserialize(d)? {
            Any::Q(q) => {
                decode(q.lo, q.hi, &q.q).ok_or_else(|| serde::de::Error::custom("bad base64 in a CFD field plane"))
            }
            Any::Plain(v) => Ok(v.into_iter().map(|x| x.unwrap_or(f32::NAN)).collect()),
        }
    }
}

/// Serde form of a `u8` plane: base64 of the bytes (reads plain number arrays as well).
pub mod packed_u8 {
    use serde::{Deserialize, Deserializer, Serializer};

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Any {
        B(String),
        Plain(Vec<u8>),
    }

    pub fn serialize<S: Serializer>(v: &[u8], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&crate::model::base64_encode(v))
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        match Any::deserialize(d)? {
            Any::B(b) => crate::model::base64_decode(&b)
                .ok_or_else(|| serde::de::Error::custom("bad base64 in a CFD solid plane")),
            Any::Plain(v) => Ok(v),
        }
    }
}

/// Whether a result has CFD field frames.
pub fn has_frames(v: &Option<CfdViz>) -> bool {
    v.as_ref().is_some_and(|c| c.domains.iter().any(|d| !d.frames.is_empty()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volume_roundtrip() {
        let v: Vec<f32> = (0..1000).map(|i| ((i as f32) * 0.11).cos() * 5.0).collect();
        let vol = VolFrame {
            n: [10, 10, 10],
            ux: QField::new(&v),
            uy: QField::new(&[1.0; 1000]),
            uz: QField::default(),
            p: QField::new(&v),
            temp: QField::default(),
            solid: vec![7; 1000],
            extra: vec![],
        };
        let js = serde_json::to_string(&vol).unwrap();
        let back: VolFrame = serde_json::from_str(&js).unwrap();
        assert_eq!(back.ux.q, vol.ux.q);
        assert!((0..1000).all(|i| (back.ux.get(i) - v[i]).abs() <= 10.0 / 65535.0 + 1e-6));
        assert!(back.temp.is_empty() && back.solid == vol.solid);
    }

    #[test]
    fn cut_plane_interpolates_the_volume() {
        let n = [4usize, 3, 2];
        let nb = 24;
        // u_x = x of the block center in a box of 4 × 3 × 2 m (unit blocks): linear, so trilinear interpolation is exact
        let ux: Vec<f32> = (0..nb).map(|c| (c % 4) as f32 + 0.5).collect();
        let vol = VolFrame {
            n,
            ux: QField::new(&ux),
            uy: QField::new(&vec![1.0; nb]),
            uz: QField::new(&vec![0.0; nb]),
            p: QField::new(&vec![0.0; nb]),
            temp: QField::default(),
            solid: vec![0; nb],
            extra: vec![],
        };
        let fr = FieldFrame { vol: Some(Box::new(vol)), ..Default::default() };
        let p = fr.cut_plane([4.0, 3.0, 2.0], [0, 1, 2], 2, 0.5).unwrap();
        let (i, j) = (p.w / 2, p.h / 2);
        let x = (i as f64 + 0.5) / p.w as f64 * 4.0;
        assert!((p.ua[j * p.w + i] as f64 - x).abs() < 1e-3);
        assert!((p.ub[j * p.w + i] - 1.0).abs() < 1e-3);
        // the x–z plane: horizontal axis x, vertical z
        let q = fr.cut_plane([4.0, 3.0, 2.0], [0, 1, 2], 1, 0.5).unwrap();
        assert!(q.w > q.h, "4 m wide, 2 m high");
        assert!((q.ua[(q.h / 2) * q.w + q.w / 2] as f64 - (((q.w / 2) as f64 + 0.5) / q.w as f64 * 4.0)).abs() < 1e-3);
        let dv = DomainViz { size: [4.0, 3.0, 2.0], ..Default::default() }.plane_view(1, 0.5);
        assert_eq!(dv.axes, [0, 2, 1]);
        assert_eq!(dv.extent, [4.0, 2.0]);
        assert!(FieldFrame::default().cut_plane([4.0, 3.0, 2.0], [0, 1, 2], 2, 0.5).is_none());
    }

    #[test]
    fn packed_planes_roundtrip() {
        let ua: Vec<f32> = (0..500).map(|i| ((i as f32) * 0.37).sin() * 3.0 - 1.0).collect();
        let fr = FieldFrame {
            t: 1.5,
            w: 25,
            h: 20,
            origin: [0.1, -0.2],
            ua: ua.clone(),
            ub: vec![0.25; 500],
            un: vec![],
            p: ua.iter().map(|x| x * 100.0).collect(),
            temp: vec![],
            solid: (0..500).map(|i| (i % 256) as u8).collect(),
            lo_n: 0.0,
            poses: vec![],
            surf_p: vec![],
            vol: None,
            extra: vec![],
            particles: vec![],
        };
        let js = serde_json::to_string(&fr).unwrap();
        let back: FieldFrame = serde_json::from_str(&js).unwrap();
        let span = 6.0;
        assert!(back.ua.iter().zip(&ua).all(|(a, b)| (a - b).abs() <= span / 65535.0), "16-bit quantization");
        assert!(back.ub.iter().all(|x| *x == 0.25), "a constant plane comes back exactly");
        assert!(back.un.is_empty() && back.temp.is_empty());
        assert_eq!(back.solid, fr.solid);
        // older results: plain number arrays
        let old =
            r#"{"t":0,"w":2,"h":1,"origin":[0,0],"ua":[1.0,2.0],"ub":[0.0,null],"un":[0,0],"p":[0,0],"solid":[0,255]}"#;
        let o: FieldFrame = serde_json::from_str(old).unwrap();
        assert_eq!(o.ua, vec![1.0, 2.0]);
        assert!(o.ub[1].is_nan());
        assert_eq!(o.solid, vec![0, 255]);
    }
}
