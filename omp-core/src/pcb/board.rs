//! PCB board data model (`BoardModel`): stackup, nets, net classes, footprints, pads, tracks,
//! arcs, vias, copper zones, board outline/cutouts, `geom2d` polygon conversion, and deterministic
//! SHA-256 geometry hashing for incremental re-evaluation.
//!
//! # Units
//! Coordinates and dimensions stored in `BoardModel` use millimetres (`mm`) for planar ECAD
//! coordinates and thicknesses to match native KiCad / IPC-2581 conventions, while helper methods
//! provide direct SI (`m`) conversions for field solvers. Material properties use SI units:
//! conductivity in `S/m`, resistivity in `Ω·m`, thermal conductivity in `W/(m·K)`, dielectric
//! permittivity relative to vacuum `ε_r` (dimensionless), loss tangent `tan δ` (dimensionless),
//! and RMS surface roughness in `µm`.

use crate::geom2d::{BoolOp, Feature, Geom2D, P, Shape, point_in_region};
use crate::hash::sha256_hex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// 2D point in millimetres `[x_mm, y_mm]`.
pub type Point2 = [f64; 2];

/// Axis-aligned 2D bounding box in millimetres.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BBox2 {
    pub min: Point2,
    pub max: Point2,
}

impl BBox2 {
    pub fn new(min: Point2, max: Point2) -> Self {
        Self { min, max }
    }

    pub fn from_points(pts: &[Point2]) -> Option<Self> {
        let first = *pts.first()?;
        let mut lo = first;
        let mut hi = first;
        for &p in &pts[1..] {
            lo[0] = lo[0].min(p[0]);
            lo[1] = lo[1].min(p[1]);
            hi[0] = hi[0].max(p[0]);
            hi[1] = hi[1].max(p[1]);
        }
        Some(Self { min: lo, max: hi })
    }

    pub fn width(&self) -> f64 {
        (self.max[0] - self.min[0]).max(0.0)
    }

    pub fn height(&self) -> f64 {
        (self.max[1] - self.min[1]).max(0.0)
    }

    pub fn area(&self) -> f64 {
        self.width() * self.height()
    }

    pub fn center(&self) -> Point2 {
        [0.5 * (self.min[0] + self.max[0]), 0.5 * (self.min[1] + self.max[1])]
    }

    pub fn contains(&self, p: Point2) -> bool {
        p[0] >= self.min[0] && p[0] <= self.max[0] && p[1] >= self.min[1] && p[1] <= self.max[1]
    }

    pub fn expand(&mut self, p: Point2) {
        self.min[0] = self.min[0].min(p[0]);
        self.min[1] = self.min[1].min(p[1]);
        self.max[0] = self.max[0].max(p[0]);
        self.max[1] = self.max[1].max(p[1]);
    }
}

/// Physical role of a layer in the PCB stackup.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LayerKind {
    Signal,
    Plane,
    Mixed,
    Dielectric,
    SolderMask,
    Silkscreen,
}

/// One physical layer in a PCB stackup (top-to-bottom order).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StackupLayer {
    /// Canonical layer name (e.g., `"F.Cu"`, `"In1.Cu"`, `"Core1"`, `"B.Cu"`).
    pub name: String,
    pub kind: LayerKind,
    /// Layer thickness [mm].
    pub thickness_mm: f64,
    /// Copper weight [oz/ft²] when conductive (1 oz ≈ 0.035 mm).
    #[serde(default)]
    pub copper_oz: f64,
    /// Relative permittivity at reference frequency (dimensionless; dielectric layers).
    #[serde(default = "default_er")]
    pub eps_r: f64,
    /// Reference frequency for `eps_r` and `tan_d` [Hz] (default 1 GHz).
    #[serde(default = "default_f_ref")]
    pub f_ref_hz: f64,
    /// Loss tangent `tan δ` at reference frequency (dimensionless).
    #[serde(default = "default_tan_d")]
    pub tan_d: f64,
    /// Copper RMS surface roughness `R_q` [µm] (typical ED copper: 0.5–2.0 µm).
    #[serde(default = "default_roughness")]
    pub roughness_um: f64,
    /// Bulk conductivity [S/m] at 20 °C (annealed copper ≈ 5.8e7 S/m).
    #[serde(default = "default_sigma")]
    pub conductivity_s_m: f64,
    /// Thermal conductivity [W/(m·K)] (copper ≈ 385, FR-4 ≈ 0.35).
    #[serde(default = "default_k_th")]
    pub k_th_w_mk: f64,
    /// Optional assigned net name for dedicated reference / power planes.
    #[serde(default)]
    pub plane_net: Option<String>,
}

fn default_er() -> f64 {
    4.2
}
fn default_f_ref() -> f64 {
    1.0e9
}
fn default_tan_d() -> f64 {
    0.02
}
fn default_roughness() -> f64 {
    1.0
}
fn default_sigma() -> f64 {
    5.8e7
}
fn default_k_th() -> f64 {
    0.35
}

impl StackupLayer {
    pub fn copper(name: impl Into<String>, kind: LayerKind, oz: f64, plane_net: Option<&str>) -> Self {
        Self {
            name: name.into(),
            kind,
            thickness_mm: oz * 0.035,
            copper_oz: oz,
            eps_r: 1.0,
            f_ref_hz: 1.0e9,
            tan_d: 0.0,
            roughness_um: 1.0,
            conductivity_s_m: 5.8e7,
            k_th_w_mk: 385.0,
            plane_net: plane_net.map(str::to_string),
        }
    }

    pub fn dielectric(name: impl Into<String>, thickness_mm: f64, eps_r: f64, tan_d: f64) -> Self {
        Self {
            name: name.into(),
            kind: LayerKind::Dielectric,
            thickness_mm,
            copper_oz: 0.0,
            eps_r,
            f_ref_hz: 1.0e9,
            tan_d,
            roughness_um: 0.0,
            conductivity_s_m: 0.0,
            k_th_w_mk: 0.35,
            plane_net: None,
        }
    }

    pub fn is_copper(&self) -> bool {
        matches!(self.kind, LayerKind::Signal | LayerKind::Plane | LayerKind::Mixed)
    }

    /// Djordjevic–Sarkar frequency-dependent relative permittivity approximation at `freq_hz`.
    ///
    /// Uses the causal wideband logarithmic dispersion relation with `f1 = 10 kHz`, `f2 = 100 GHz`:
    /// `ε_r(f) = ε_r(f_ref) - (ε_r(f_ref) * tan_d * 2 / π) * ln(f / f_ref)` clamped to `[1.0, 100.0]`.
    pub fn eps_r_at(&self, freq_hz: f64) -> f64 {
        if self.is_copper() || freq_hz <= 0.0 {
            return self.eps_r;
        }
        let f_ref = self.f_ref_hz.max(1.0);
        let slope = 2.0 * self.eps_r * self.tan_d / std::f64::consts::PI;
        (self.eps_r - slope * (freq_hz / f_ref).ln()).clamp(1.0, 100.0)
    }
}

/// Complete PCB stackup ordered from top (`z = 0`) to bottom (`z = total_thickness_mm`).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Stackup {
    pub layers: Vec<StackupLayer>,
}

impl Stackup {
    /// Standard 4-layer FR-4 stackup: F.Cu (1 oz) / Prepreg 0.2 mm / In1.Cu (GND, 1 oz) /
    /// Core 1.06 mm / In2.Cu (PWR, 1 oz) / Prepreg 0.2 mm / B.Cu (1 oz). Total ≈ 1.60 mm.
    pub fn standard_4layer() -> Self {
        Self {
            layers: vec![
                StackupLayer::copper("F.Cu", LayerKind::Signal, 1.0, None),
                StackupLayer::dielectric("Prepreg1", 0.20, 4.2, 0.018),
                StackupLayer::copper("In1.Cu", LayerKind::Plane, 1.0, Some("GND")),
                StackupLayer::dielectric("Core", 1.06, 4.4, 0.020),
                StackupLayer::copper("In2.Cu", LayerKind::Plane, 1.0, Some("PWR")),
                StackupLayer::dielectric("Prepreg2", 0.20, 4.2, 0.018),
                StackupLayer::copper("B.Cu", LayerKind::Signal, 1.0, None),
            ],
        }
    }

    /// Standard 2-layer 1.6 mm FR-4 stackup.
    pub fn standard_2layer() -> Self {
        Self {
            layers: vec![
                StackupLayer::copper("F.Cu", LayerKind::Signal, 1.0, None),
                StackupLayer::dielectric("Core", 1.53, 4.4, 0.020),
                StackupLayer::copper("B.Cu", LayerKind::Plane, 1.0, Some("GND")),
            ],
        }
    }

    pub fn total_thickness_mm(&self) -> f64 {
        self.layers.iter().map(|l| l.thickness_mm).sum()
    }

    pub fn copper_layers(&self) -> Vec<(usize, &StackupLayer)> {
        self.layers.iter().enumerate().filter(|(_, l)| l.is_copper()).collect()
    }

    pub fn layer_index(&self, name: &str) -> Option<usize> {
        self.layers.iter().position(|l| l.name == name)
    }

    /// Z-coordinate [mm] of the mid-plane of layer `idx` measured from top (`0.0`).
    pub fn layer_z_mm(&self, idx: usize) -> f64 {
        let mut z = 0.0;
        for (i, l) in self.layers.iter().enumerate() {
            if i == idx {
                return z + 0.5 * l.thickness_mm;
            }
            z += l.thickness_mm;
        }
        z
    }

    /// Nearest adjacent copper plane to copper layer `layer_name`, returning
    /// `(plane_name, dielectric_thickness_mm, effective_eps_r, tan_d)`.
    pub fn adjacent_reference_plane(&self, layer_name: &str) -> Option<(String, f64, f64, f64)> {
        let idx = self.layer_index(layer_name)?;
        let search = |range: Vec<usize>| -> Option<(String, f64, f64, f64)> {
            let mut h_sum = 0.0;
            let mut er_h = 0.0;
            let mut td_h = 0.0;
            for j in range {
                let l = &self.layers[j];
                if l.is_copper() {
                    if matches!(l.kind, LayerKind::Plane | LayerKind::Mixed) && h_sum > 0.0 {
                        return Some((l.name.clone(), h_sum, er_h / h_sum, td_h / h_sum));
                    }
                    return None;
                } else if l.kind == LayerKind::Dielectric {
                    h_sum += l.thickness_mm;
                    er_h += l.eps_r * l.thickness_mm;
                    td_h += l.tan_d * l.thickness_mm;
                }
            }
            None
        };
        let above = search((0..idx).rev().collect());
        let below = search(((idx + 1)..self.layers.len()).collect());
        match (above, below) {
            (Some(a), Some(b)) => {
                if a.1 <= b.1 {
                    Some(a)
                } else {
                    Some(b)
                }
            }
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
    }

    /// Returns whether copper layer `layer_name` is an outer layer (topmost or bottommost copper).
    pub fn is_outer_copper(&self, layer_name: &str) -> bool {
        let cu = self.copper_layers();
        match (cu.first(), cu.last()) {
            (Some((_, first)), Some((_, last))) => first.name == layer_name || last.name == layer_name,
            _ => true,
        }
    }
}

/// Electrical net definition.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Net {
    pub id: u32,
    pub name: String,
    #[serde(default)]
    pub class: String,
    #[serde(default)]
    pub is_power: bool,
    #[serde(default)]
    pub is_ground: bool,
    #[serde(default)]
    pub is_analog: bool,
    #[serde(default)]
    pub is_high_speed: bool,
    #[serde(default)]
    pub diff_pair_partner: Option<String>,
}

/// Net class design rules extracted from ECAD or user configuration.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NetClass {
    pub name: String,
    pub trace_width_mm: f64,
    pub clearance_mm: f64,
    pub via_dia_mm: f64,
    pub via_drill_mm: f64,
    #[serde(default)]
    pub diff_pair_width_mm: Option<f64>,
    #[serde(default)]
    pub diff_pair_gap_mm: Option<f64>,
    #[serde(default)]
    pub nets: Vec<String>,
}

/// Pad shape geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PadShape {
    Circle,
    Rect,
    RoundRect,
    Oval,
}

/// Component pad (SMD or through-hole).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pad {
    pub number: String,
    /// Pad center in board coordinates [mm].
    pub pos_mm: Point2,
    /// Pad size `[w_mm, h_mm]`.
    pub size_mm: [f64; 2],
    pub shape: PadShape,
    /// Drill diameter [mm] (`0.0` for SMD pads).
    #[serde(default)]
    pub drill_mm: f64,
    pub layers: Vec<String>,
    pub net: String,
}

/// Placed electronic component footprint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Footprint {
    pub refdes: String,
    pub value: String,
    pub package: String,
    pub pos_mm: Point2,
    pub rot_deg: f64,
    /// Mounting layer (`"F.Cu"` or `"B.Cu"`).
    pub layer: String,
    /// Component courtyard size `[w_mm, h_mm]` for thermal/placement calculations.
    #[serde(default = "default_courtyard")]
    pub size_mm: [f64; 2],
    /// Optional steady-state power dissipation [W].
    #[serde(default)]
    pub power_w: f64,
    #[serde(default)]
    pub pads: Vec<Pad>,
}

fn default_courtyard() -> [f64; 2] {
    [4.0, 4.0]
}

impl Footprint {
    pub fn bbox(&self) -> BBox2 {
        let hw = 0.5 * self.size_mm[0].max(0.5);
        let hh = 0.5 * self.size_mm[1].max(0.5);
        let mut bb = BBox2::new([self.pos_mm[0] - hw, self.pos_mm[1] - hh], [self.pos_mm[0] + hw, self.pos_mm[1] + hh]);
        for pad in &self.pads {
            bb.expand([pad.pos_mm[0] - 0.5 * pad.size_mm[0], pad.pos_mm[1] - 0.5 * pad.size_mm[1]]);
            bb.expand([pad.pos_mm[0] + 0.5 * pad.size_mm[0], pad.pos_mm[1] + 0.5 * pad.size_mm[1]]);
        }
        bb
    }
}

/// Straight copper trace segment on a single copper layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Track {
    pub start_mm: Point2,
    pub end_mm: Point2,
    pub width_mm: f64,
    pub layer: String,
    pub net: String,
}

impl Track {
    pub fn length_mm(&self) -> f64 {
        let dx = self.end_mm[0] - self.start_mm[0];
        let dy = self.end_mm[1] - self.start_mm[1];
        (dx * dx + dy * dy).sqrt()
    }

    pub fn midpoint_mm(&self) -> Point2 {
        [0.5 * (self.start_mm[0] + self.end_mm[0]), 0.5 * (self.start_mm[1] + self.end_mm[1])]
    }
}

/// Circular arc copper trace segment (defined by start, mid-point on arc, and end).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ArcTrack {
    pub start_mm: Point2,
    pub mid_mm: Point2,
    pub end_mm: Point2,
    pub width_mm: f64,
    pub layer: String,
    pub net: String,
}

impl ArcTrack {
    /// Approximate arc length [mm] via two-chord / circumcircle integration.
    pub fn length_mm(&self) -> f64 {
        let a = self.start_mm;
        let m = self.mid_mm;
        let b = self.end_mm;
        let d = 2.0 * (a[0] * (m[1] - b[1]) + m[0] * (b[1] - a[1]) + b[0] * (a[1] - m[1]));
        let c1 = ((m[0] - a[0]).hypot(m[1] - a[1])) + ((b[0] - m[0]).hypot(b[1] - m[1]));
        if d.abs() < 1e-12 {
            return c1;
        }
        let a2 = a[0] * a[0] + a[1] * a[1];
        let m2 = m[0] * m[0] + m[1] * m[1];
        let b2 = b[0] * b[0] + b[1] * b[1];
        let cx = (a2 * (m[1] - b[1]) + m2 * (b[1] - a[1]) + b2 * (a[1] - m[1])) / d;
        let cy = (a2 * (b[0] - m[0]) + m2 * (a[0] - b[0]) + b2 * (m[0] - a[0])) / d;
        let r = (a[0] - cx).hypot(a[1] - cy);
        let ang_a = (a[1] - cy).atan2(a[0] - cx);
        let ang_m = (m[1] - cy).atan2(m[0] - cx);
        let ang_b = (b[1] - cy).atan2(b[0] - cx);
        let wrap = |x: f64| {
            let mut v = x % std::f64::consts::TAU;
            if v < 0.0 {
                v += std::f64::consts::TAU;
            }
            v
        };
        let d_am = wrap(ang_m - ang_a);
        let d_ab = wrap(ang_b - ang_a);
        let sweep = if d_am <= d_ab { d_ab } else { std::f64::consts::TAU - d_ab };
        r * sweep
    }
}

/// Via drill span classification.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ViaKind {
    Through,
    Blind,
    Buried,
    Micro,
}

/// Copper-plated via connecting two or more layers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Via {
    pub pos_mm: Point2,
    /// Outer pad diameter [mm].
    pub size_mm: f64,
    /// Finished drill diameter [mm].
    pub drill_mm: f64,
    /// Copper plating wall thickness [mm] (typical 0.025 mm = 25 µm).
    #[serde(default = "default_plating")]
    pub plating_mm: f64,
    /// Antipad clearance diameter on non-connected planes [mm].
    #[serde(default)]
    pub antipad_mm: f64,
    pub start_layer: String,
    pub end_layer: String,
    pub kind: ViaKind,
    pub net: String,
}

fn default_plating() -> f64 {
    0.025
}

impl Via {
    pub fn effective_antipad_mm(&self) -> f64 {
        if self.antipad_mm > self.size_mm { self.antipad_mm } else { self.size_mm + 0.4 }
    }
}

/// Filled copper zone / pour on a single layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Zone {
    pub name: String,
    pub net: String,
    pub layer: String,
    /// Outer boundary polygon [mm].
    pub outline_mm: Vec<Point2>,
    /// Filled copper polygon islands [mm] (if empty, `outline_mm` is treated as filled).
    #[serde(default)]
    pub filled_polygons_mm: Vec<Vec<Point2>>,
    /// Cutout holes inside this copper pour [mm].
    #[serde(default)]
    pub cutouts_mm: Vec<Vec<Point2>>,
}

impl Zone {
    pub fn active_polygons(&self) -> Vec<&[Point2]> {
        if !self.filled_polygons_mm.is_empty() {
            self.filled_polygons_mm.iter().map(Vec::as_slice).collect()
        } else if !self.outline_mm.is_empty() {
            vec![self.outline_mm.as_slice()]
        } else {
            vec![]
        }
    }

    pub fn contains_point(&self, p: Point2) -> bool {
        let in_fill = self.active_polygons().iter().any(|poly| point_in_poly(p, poly));
        if !in_fill {
            return false;
        }
        !self.cutouts_mm.iter().any(|hole| point_in_poly(p, hole))
    }

    pub fn area_mm2(&self) -> f64 {
        let fill: f64 = self.active_polygons().iter().map(|p| poly_area(p).abs()).sum();
        let holes: f64 = self.cutouts_mm.iter().map(|p| poly_area(p).abs()).sum();
        (fill - holes).max(0.0)
    }
}

/// Internal board slot or cutout polygon.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Cutout {
    pub name: String,
    pub polygon_mm: Vec<Point2>,
}

/// Complete ECAD board model.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct BoardModel {
    pub name: String,
    #[serde(default)]
    pub source_format: String,
    #[serde(default)]
    pub source_version: String,
    pub stackup: Stackup,
    /// Closed board perimeter polygon (`Edge.Cuts`) [mm].
    pub outline_mm: Vec<Point2>,
    #[serde(default)]
    pub cutouts: Vec<Cutout>,
    #[serde(default)]
    pub nets: Vec<Net>,
    #[serde(default)]
    pub net_classes: Vec<NetClass>,
    #[serde(default)]
    pub footprints: Vec<Footprint>,
    #[serde(default)]
    pub tracks: Vec<Track>,
    #[serde(default)]
    pub arcs: Vec<ArcTrack>,
    #[serde(default)]
    pub vias: Vec<Via>,
    #[serde(default)]
    pub zones: Vec<Zone>,
}

impl BoardModel {
    /// Board bounding box in millimetres (falls back to all geometry if `outline_mm` is empty).
    pub fn bbox_mm(&self) -> BBox2 {
        if let Some(bb) = BBox2::from_points(&self.outline_mm) {
            return bb;
        }
        let mut pts = Vec::new();
        for fp in &self.footprints {
            pts.push(fp.pos_mm);
        }
        for t in &self.tracks {
            pts.push(t.start_mm);
            pts.push(t.end_mm);
        }
        for v in &self.vias {
            pts.push(v.pos_mm);
        }
        for z in &self.zones {
            pts.extend_from_slice(&z.outline_mm);
        }
        BBox2::from_points(&pts).unwrap_or(BBox2::new([0.0, 0.0], [100.0, 80.0]))
    }

    pub fn board_area_mm2(&self) -> f64 {
        let outer = if self.outline_mm.len() >= 3 { poly_area(&self.outline_mm).abs() } else { self.bbox_mm().area() };
        let holes: f64 = self.cutouts.iter().map(|c| poly_area(&c.polygon_mm).abs()).sum();
        (outer - holes).max(1.0)
    }

    /// Converts one copper layer's fills, tracks, and pads into a `crate::geom2d::Geom2D` in SI metres.
    pub fn layer_to_geom2d(&self, layer_name: &str, net_filter: Option<&str>) -> Geom2D {
        let mut features = Vec::new();
        let mm_to_m = |p: Point2| -> P { [p[0] * 1e-3, p[1] * 1e-3] };

        for (zi, zone) in self.zones.iter().enumerate() {
            if zone.layer != layer_name {
                continue;
            }
            if let Some(nf) = net_filter
                && zone.net != nf
            {
                continue;
            }
            for (pi, poly) in zone.active_polygons().into_iter().enumerate() {
                if poly.len() >= 3 {
                    features.push(Feature {
                        name: format!("zone_{zi}_{pi}_{}", zone.net),
                        enabled: true,
                        op: BoolOp::Add,
                        shape: Shape::Polygon { pts: poly.iter().copied().map(mm_to_m).collect() },
                    });
                }
            }
            for (hi, hole) in zone.cutouts_mm.iter().enumerate() {
                if hole.len() >= 3 {
                    features.push(Feature {
                        name: format!("zone_{zi}_hole_{hi}"),
                        enabled: true,
                        op: BoolOp::Subtract,
                        shape: Shape::Polygon { pts: hole.iter().copied().map(mm_to_m).collect() },
                    });
                }
            }
        }

        for (ti, tr) in self.tracks.iter().enumerate() {
            if tr.layer != layer_name {
                continue;
            }
            if let Some(nf) = net_filter
                && tr.net != nf
            {
                continue;
            }
            if let Some(rect_pts) = track_capsule_polygon(tr.start_mm, tr.end_mm, tr.width_mm) {
                features.push(Feature {
                    name: format!("track_{ti}_{}", tr.net),
                    enabled: true,
                    op: BoolOp::Add,
                    shape: Shape::Polygon { pts: rect_pts.into_iter().map(mm_to_m).collect() },
                });
            }
        }

        for fp in &self.footprints {
            for pad in &fp.pads {
                let on_layer = pad.layers.iter().any(|l| l == layer_name || l == "*.Cu");
                if !on_layer {
                    continue;
                }
                if let Some(nf) = net_filter
                    && pad.net != nf
                {
                    continue;
                }
                let shape = match pad.shape {
                    PadShape::Circle => Shape::Circle {
                        center: mm_to_m(pad.pos_mm),
                        radius: 0.5 * pad.size_mm[0].max(pad.size_mm[1]) * 1e-3,
                    },
                    PadShape::Rect | PadShape::RoundRect | PadShape::Oval => Shape::Rect {
                        center: mm_to_m(pad.pos_mm),
                        size: [pad.size_mm[0] * 1e-3, pad.size_mm[1] * 1e-3],
                        angle_deg: fp.rot_deg,
                    },
                };
                features.push(Feature {
                    name: format!("pad_{}_{}", fp.refdes, pad.number),
                    enabled: true,
                    op: BoolOp::Add,
                    shape,
                });
            }
        }

        Geom2D { features }
    }

    /// Converts all copper layers into a map `layer_name -> Geom2D` (SI metres).
    pub fn all_copper_geom2d(&self) -> BTreeMap<String, Geom2D> {
        let mut out = BTreeMap::new();
        for (_, l) in self.stackup.copper_layers() {
            out.insert(l.name.clone(), self.layer_to_geom2d(&l.name, None));
        }
        out
    }

    /// Estimates copper area fraction `[0.0, 1.0]` on a given copper layer.
    pub fn copper_fraction_on_layer(&self, layer_name: &str) -> f64 {
        let board_area = self.board_area_mm2();
        let mut cu_area = 0.0;
        for z in &self.zones {
            if z.layer == layer_name {
                cu_area += z.area_mm2();
            }
        }
        for t in &self.tracks {
            if t.layer == layer_name {
                cu_area += t.length_mm() * t.width_mm;
            }
        }
        for a in &self.arcs {
            if a.layer == layer_name {
                cu_area += a.length_mm() * a.width_mm;
            }
        }
        for fp in &self.footprints {
            for p in &fp.pads {
                if p.layers.iter().any(|l| l == layer_name || l == "*.Cu") {
                    cu_area += p.size_mm[0] * p.size_mm[1];
                }
            }
        }
        // Dedicated solid planes with no explicit zones default to 85 % copper fill.
        if cu_area == 0.0 && self.stackup.layers.iter().any(|l| l.name == layer_name && l.kind == LayerKind::Plane) {
            return 0.85;
        }
        (cu_area / board_area).clamp(0.02, 0.98)
    }

    /// Deterministic SHA-256 geometry hash for a single net (tracks, arcs, vias, pads, stackup).
    pub fn net_geometry_hash(&self, net_name: &str) -> String {
        let mut buf = String::with_capacity(512);
        for l in &self.stackup.layers {
            buf.push_str(&format!("L:{}:{:.4}:{:.4}:{:.4};", l.name, l.thickness_mm, l.eps_r, l.tan_d));
        }
        for t in &self.tracks {
            if t.net == net_name {
                buf.push_str(&format!(
                    "T:{}:{:.4},{:.4}-{:.4},{:.4}:{:.4};",
                    t.layer, t.start_mm[0], t.start_mm[1], t.end_mm[0], t.end_mm[1], t.width_mm
                ));
            }
        }
        for a in &self.arcs {
            if a.net == net_name {
                buf.push_str(&format!(
                    "A:{}:{:.4},{:.4}-{:.4},{:.4}-{:.4},{:.4}:{:.4};",
                    a.layer,
                    a.start_mm[0],
                    a.start_mm[1],
                    a.mid_mm[0],
                    a.mid_mm[1],
                    a.end_mm[0],
                    a.end_mm[1],
                    a.width_mm
                ));
            }
        }
        for v in &self.vias {
            if v.net == net_name {
                buf.push_str(&format!(
                    "V:{:.4},{:.4}:{:.4},{:.4}:{}-{};",
                    v.pos_mm[0], v.pos_mm[1], v.size_mm, v.drill_mm, v.start_layer, v.end_layer
                ));
            }
        }
        for z in &self.zones {
            if z.net == net_name {
                buf.push_str(&format!("Z:{}:{:.4};", z.layer, z.area_mm2()));
            }
        }
        sha256_hex(buf.as_bytes())
    }

    /// Deterministic SHA-256 hash of the entire board geometry + stackup.
    pub fn board_hash(&self) -> String {
        let bytes = serde_json::to_vec(self).unwrap_or_default();
        sha256_hex(&bytes)
    }

    /// Returns whether point `p` lies inside the board outline (and outside any board cutout).
    pub fn point_inside_board(&self, p: Point2) -> bool {
        if self.outline_mm.len() < 3 {
            return self.bbox_mm().contains(p);
        }
        let mut rings = vec![self.outline_mm.clone()];
        for c in &self.cutouts {
            if c.polygon_mm.len() >= 3 {
                rings.push(c.polygon_mm.clone());
            }
        }
        point_in_region(p, &rings)
    }

    /// Returns a clean 4-layer mixed-signal reference board suitable for benchmarks and unit tests.
    pub fn sample_4layer_mixed_signal() -> Self {
        let outline_mm = vec![[0.0, 0.0], [100.0, 0.0], [100.0, 80.0], [0.0, 80.0]];
        let stackup = Stackup::standard_4layer();
        let nets = vec![
            Net {
                id: 1,
                name: "GND".into(),
                class: "Power".into(),
                is_power: false,
                is_ground: true,
                is_analog: false,
                is_high_speed: false,
                diff_pair_partner: None,
            },
            Net {
                id: 2,
                name: "VDD_3V3".into(),
                class: "Power".into(),
                is_power: true,
                is_ground: false,
                is_analog: false,
                is_high_speed: false,
                diff_pair_partner: None,
            },
            Net {
                id: 3,
                name: "USB_DP".into(),
                class: "Diff90".into(),
                is_power: false,
                is_ground: false,
                is_analog: false,
                is_high_speed: true,
                diff_pair_partner: Some("USB_DN".into()),
            },
            Net {
                id: 4,
                name: "USB_DN".into(),
                class: "Diff90".into(),
                is_power: false,
                is_ground: false,
                is_analog: false,
                is_high_speed: true,
                diff_pair_partner: Some("USB_DP".into()),
            },
            Net {
                id: 5,
                name: "ADC_IN".into(),
                class: "Analog".into(),
                is_power: false,
                is_ground: false,
                is_analog: true,
                is_high_speed: false,
                diff_pair_partner: None,
            },
            Net {
                id: 6,
                name: "FPGA_CLK".into(),
                class: "HighSpeed".into(),
                is_power: false,
                is_ground: false,
                is_analog: false,
                is_high_speed: true,
                diff_pair_partner: None,
            },
        ];
        let net_classes = vec![
            NetClass {
                name: "Default".into(),
                trace_width_mm: 0.25,
                clearance_mm: 0.2,
                via_dia_mm: 0.6,
                via_drill_mm: 0.3,
                diff_pair_width_mm: None,
                diff_pair_gap_mm: None,
                nets: vec![],
            },
            NetClass {
                name: "Power".into(),
                trace_width_mm: 0.8,
                clearance_mm: 0.25,
                via_dia_mm: 0.8,
                via_drill_mm: 0.4,
                diff_pair_width_mm: None,
                diff_pair_gap_mm: None,
                nets: vec!["GND".into(), "VDD_3V3".into()],
            },
            NetClass {
                name: "Diff90".into(),
                trace_width_mm: 0.28,
                clearance_mm: 0.2,
                via_dia_mm: 0.5,
                via_drill_mm: 0.25,
                diff_pair_width_mm: Some(0.28),
                diff_pair_gap_mm: Some(0.18),
                nets: vec!["USB_DP".into(), "USB_DN".into()],
            },
        ];
        let footprints = vec![
            Footprint {
                refdes: "U1".into(),
                value: "FPGA_QFN144".into(),
                package: "QFN-144".into(),
                pos_mm: [55.0, 42.0],
                rot_deg: 0.0,
                layer: "F.Cu".into(),
                size_mm: [20.0, 20.0],
                power_w: 3.5,
                pads: vec![
                    Pad {
                        number: "1".into(),
                        pos_mm: [46.0, 42.0],
                        size_mm: [0.5, 0.5],
                        shape: PadShape::Rect,
                        drill_mm: 0.0,
                        layers: vec!["F.Cu".into()],
                        net: "VDD_3V3".into(),
                    },
                    Pad {
                        number: "2".into(),
                        pos_mm: [55.0, 33.0],
                        size_mm: [0.5, 0.5],
                        shape: PadShape::Rect,
                        drill_mm: 0.0,
                        layers: vec!["F.Cu".into()],
                        net: "USB_DP".into(),
                    },
                    Pad {
                        number: "3".into(),
                        pos_mm: [55.5, 33.0],
                        size_mm: [0.5, 0.5],
                        shape: PadShape::Rect,
                        drill_mm: 0.0,
                        layers: vec!["F.Cu".into()],
                        net: "USB_DN".into(),
                    },
                    Pad {
                        number: "4".into(),
                        pos_mm: [64.0, 42.0],
                        size_mm: [0.5, 0.5],
                        shape: PadShape::Rect,
                        drill_mm: 0.0,
                        layers: vec!["F.Cu".into()],
                        net: "FPGA_CLK".into(),
                    },
                ],
            },
            Footprint {
                refdes: "U2".into(),
                value: "ADC_16BIT".into(),
                package: "QFN-32".into(),
                pos_mm: [82.0, 58.0],
                rot_deg: 0.0,
                layer: "F.Cu".into(),
                size_mm: [6.0, 6.0],
                power_w: 0.45,
                pads: vec![
                    Pad {
                        number: "1".into(),
                        pos_mm: [79.0, 58.0],
                        size_mm: [0.4, 0.4],
                        shape: PadShape::Rect,
                        drill_mm: 0.0,
                        layers: vec!["F.Cu".into()],
                        net: "ADC_IN".into(),
                    },
                    Pad {
                        number: "2".into(),
                        pos_mm: [82.0, 55.0],
                        size_mm: [0.4, 0.4],
                        shape: PadShape::Rect,
                        drill_mm: 0.0,
                        layers: vec!["F.Cu".into()],
                        net: "VDD_3V3".into(),
                    },
                ],
            },
            Footprint {
                refdes: "U3".into(),
                value: "BUCK_VRM_3V3".into(),
                package: "QFN-24".into(),
                pos_mm: [18.0, 40.0],
                rot_deg: 0.0,
                layer: "F.Cu".into(),
                size_mm: [8.0, 8.0],
                power_w: 1.8,
                pads: vec![
                    Pad {
                        number: "1".into(),
                        pos_mm: [22.0, 40.0],
                        size_mm: [1.0, 1.0],
                        shape: PadShape::Rect,
                        drill_mm: 0.0,
                        layers: vec!["F.Cu".into()],
                        net: "VDD_3V3".into(),
                    },
                    Pad {
                        number: "2".into(),
                        pos_mm: [18.0, 36.0],
                        size_mm: [1.0, 1.0],
                        shape: PadShape::Rect,
                        drill_mm: 0.0,
                        layers: vec!["F.Cu".into()],
                        net: "GND".into(),
                    },
                ],
            },
            Footprint {
                refdes: "C1".into(),
                value: "100nF".into(),
                package: "0402".into(),
                pos_mm: [43.0, 42.0],
                rot_deg: 0.0,
                layer: "F.Cu".into(),
                size_mm: [1.0, 0.5],
                power_w: 0.0,
                pads: vec![
                    Pad {
                        number: "1".into(),
                        pos_mm: [42.5, 42.0],
                        size_mm: [0.5, 0.5],
                        shape: PadShape::Rect,
                        drill_mm: 0.0,
                        layers: vec!["F.Cu".into()],
                        net: "VDD_3V3".into(),
                    },
                    Pad {
                        number: "2".into(),
                        pos_mm: [43.5, 42.0],
                        size_mm: [0.5, 0.5],
                        shape: PadShape::Rect,
                        drill_mm: 0.0,
                        layers: vec!["F.Cu".into()],
                        net: "GND".into(),
                    },
                ],
            },
        ];
        let tracks = vec![
            Track {
                start_mm: [55.0, 33.0],
                end_mm: [55.0, 10.0],
                width_mm: 0.28,
                layer: "F.Cu".into(),
                net: "USB_DP".into(),
            },
            Track {
                start_mm: [55.46, 33.0],
                end_mm: [55.46, 10.0],
                width_mm: 0.28,
                layer: "F.Cu".into(),
                net: "USB_DN".into(),
            },
            Track {
                start_mm: [64.0, 42.0],
                end_mm: [78.0, 42.0],
                width_mm: 0.20,
                layer: "F.Cu".into(),
                net: "FPGA_CLK".into(),
            },
            Track {
                start_mm: [79.0, 58.0],
                end_mm: [92.0, 58.0],
                width_mm: 0.20,
                layer: "F.Cu".into(),
                net: "ADC_IN".into(),
            },
            Track {
                start_mm: [22.0, 40.0],
                end_mm: [46.0, 42.0],
                width_mm: 1.2,
                layer: "F.Cu".into(),
                net: "VDD_3V3".into(),
            },
        ];
        let vias = vec![
            Via {
                pos_mm: [43.8, 42.0],
                size_mm: 0.6,
                drill_mm: 0.3,
                plating_mm: 0.025,
                antipad_mm: 1.0,
                start_layer: "F.Cu".into(),
                end_layer: "B.Cu".into(),
                kind: ViaKind::Through,
                net: "GND".into(),
            },
            Via {
                pos_mm: [42.0, 42.0],
                size_mm: 0.6,
                drill_mm: 0.3,
                plating_mm: 0.025,
                antipad_mm: 1.0,
                start_layer: "F.Cu".into(),
                end_layer: "B.Cu".into(),
                kind: ViaKind::Through,
                net: "VDD_3V3".into(),
            },
            Via {
                pos_mm: [22.5, 40.0],
                size_mm: 0.8,
                drill_mm: 0.4,
                plating_mm: 0.025,
                antipad_mm: 1.2,
                start_layer: "F.Cu".into(),
                end_layer: "B.Cu".into(),
                kind: ViaKind::Through,
                net: "VDD_3V3".into(),
            },
            Via {
                pos_mm: [55.0, 42.0],
                size_mm: 0.6,
                drill_mm: 0.3,
                plating_mm: 0.025,
                antipad_mm: 1.0,
                start_layer: "F.Cu".into(),
                end_layer: "B.Cu".into(),
                kind: ViaKind::Through,
                net: "GND".into(),
            },
        ];
        let zones = vec![
            Zone {
                name: "GND_In1".into(),
                net: "GND".into(),
                layer: "In1.Cu".into(),
                outline_mm: vec![[1.0, 1.0], [99.0, 1.0], [99.0, 79.0], [1.0, 79.0]],
                filled_polygons_mm: vec![vec![[1.0, 1.0], [99.0, 1.0], [99.0, 79.0], [1.0, 79.0]]],
                cutouts_mm: vec![],
            },
            Zone {
                name: "VDD_In2".into(),
                net: "VDD_3V3".into(),
                layer: "In2.Cu".into(),
                outline_mm: vec![[2.0, 2.0], [98.0, 2.0], [98.0, 78.0], [2.0, 78.0]],
                filled_polygons_mm: vec![vec![[2.0, 2.0], [98.0, 2.0], [98.0, 78.0], [2.0, 78.0]]],
                cutouts_mm: vec![],
            },
        ];

        Self {
            name: "MixedSignal_4L_Reference".into(),
            source_format: "synthetic".into(),
            source_version: "1.0".into(),
            stackup,
            outline_mm,
            cutouts: vec![],
            nets,
            net_classes,
            footprints,
            tracks,
            arcs: vec![],
            vias,
            zones,
        }
    }
}

/// Signed area of a simple polygon (shoelace formula, positive for CCW).
pub fn poly_area(poly: &[Point2]) -> f64 {
    let n = poly.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        sum += a[0] * b[1] - b[0] * a[1];
    }
    0.5 * sum
}

/// Even-odd ray-casting point-in-polygon test.
pub fn point_in_poly(p: Point2, poly: &[Point2]) -> bool {
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let a = poly[i];
        let b = poly[j];
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < (b[0] - a[0]) * (p[1] - a[1]) / (b[1] - a[1]) + a[0] {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Rectangular polygon approximation of a finite-width copper track segment.
fn track_capsule_polygon(a: Point2, b: Point2, width_mm: f64) -> Option<Vec<Point2>> {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len = dx.hypot(dy);
    let hw = 0.5 * width_mm.max(1e-4);
    if len < 1e-9 {
        return Some(vec![
            [a[0] - hw, a[1] - hw],
            [a[0] + hw, a[1] - hw],
            [a[0] + hw, a[1] + hw],
            [a[0] - hw, a[1] + hw],
        ]);
    }
    let nx = -dy / len * hw;
    let ny = dx / len * hw;
    Some(vec![[a[0] + nx, a[1] + ny], [b[0] + nx, b[1] + ny], [b[0] - nx, b[1] - ny], [a[0] - nx, a[1] - ny]])
}

/// Shortest Euclidean distance between two 2D line segments `ab` and `cd`.
pub fn segment_distance(a: Point2, b: Point2, c: Point2, d: Point2) -> f64 {
    if segments_intersect(a, b, c, d) {
        return 0.0;
    }
    let d1 = point_to_segment_distance(a, c, d);
    let d2 = point_to_segment_distance(b, c, d);
    let d3 = point_to_segment_distance(c, a, b);
    let d4 = point_to_segment_distance(d, a, b);
    d1.min(d2).min(d3).min(d4)
}

/// Shortest distance from point `p` to line segment `ab`.
pub fn point_to_segment_distance(p: Point2, a: Point2, b: Point2) -> f64 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 1e-18 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
    let proj = [a[0] + t * dx, a[1] + t * dy];
    (p[0] - proj[0]).hypot(p[1] - proj[1])
}

fn orient(a: Point2, b: Point2, c: Point2) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// Returns whether closed segments `ab` and `cd` intersect.
pub fn segments_intersect(a: Point2, b: Point2, c: Point2, d: Point2) -> bool {
    let o1 = orient(a, b, c);
    let o2 = orient(a, b, d);
    let o3 = orient(c, d, a);
    let o4 = orient(c, d, b);
    (o1 * o2 < 0.0) && (o3 * o4 < 0.0)
}
