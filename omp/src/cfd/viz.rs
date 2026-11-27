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
        let q = v.iter().map(|x| if span > 0.0 && x.is_finite() { (((x - lo) / span) * 65535.0).round().clamp(0.0, 65535.0) as u16 } else { 0 }).collect();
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
        let bytes = crate::model::base64_decode(&q.q).ok_or_else(|| serde::de::Error::custom("bad base64 in a CFD volume"))?;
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
            let q = if span > 0.0 && x.is_finite() { (((x - lo) / span) * 65535.0).round().clamp(0.0, 65535.0) as u16 } else { 0 };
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
            Any::Q(q) => decode(q.lo, q.hi, &q.q).ok_or_else(|| serde::de::Error::custom("bad base64 in a CFD field plane")),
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
            Any::B(b) => crate::model::base64_decode(&b).ok_or_else(|| serde::de::Error::custom("bad base64 in a CFD solid plane")),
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
        let vol = VolFrame { n: [10, 10, 10], ux: QField::new(&v), uy: QField::new(&[1.0; 1000]), uz: QField::default(), p: QField::new(&v), temp: QField::default(), solid: vec![7; 1000] };
        let js = serde_json::to_string(&vol).unwrap();
        let back: VolFrame = serde_json::from_str(&js).unwrap();
        assert_eq!(back.ux.q, vol.ux.q);
        assert!((0..1000).all(|i| (back.ux.get(i) - v[i]).abs() <= 10.0 / 65535.0 + 1e-6));
        assert!(back.temp.is_empty() && back.solid == vol.solid);
    }

    #[test]
    fn packed_planes_roundtrip() {
        let ua: Vec<f32> = (0..500).map(|i| ((i as f32) * 0.37).sin() * 3.0 - 1.0).collect();
        let fr = FieldFrame { t: 1.5, w: 25, h: 20, origin: [0.1, -0.2], ua: ua.clone(), ub: vec![0.25; 500], un: vec![], p: ua.iter().map(|x| x * 100.0).collect(), temp: vec![], solid: (0..500).map(|i| (i % 256) as u8).collect(), lo_n: 0.0, poses: vec![], surf_p: vec![], vol: None };
        let js = serde_json::to_string(&fr).unwrap();
        let back: FieldFrame = serde_json::from_str(&js).unwrap();
        let span = 6.0;
        assert!(back.ua.iter().zip(&ua).all(|(a, b)| (a - b).abs() <= span / 65535.0), "16-bit quantization");
        assert!(back.ub.iter().all(|x| *x == 0.25), "a constant plane comes back exactly");
        assert!(back.un.is_empty() && back.temp.is_empty());
        assert_eq!(back.solid, fr.solid);
        // older results: plain number arrays
        let old = r#"{"t":0,"w":2,"h":1,"origin":[0,0],"ua":[1.0,2.0],"ub":[0.0,null],"un":[0,0],"p":[0,0],"solid":[0,255]}"#;
        let o: FieldFrame = serde_json::from_str(old).unwrap();
        assert_eq!(o.ua, vec![1.0, 2.0]);
        assert!(o.ub[1].is_nan());
        assert_eq!(o.solid, vec![0, 255]);
    }
}
