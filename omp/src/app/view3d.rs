//! 3D viewer (egui): rigid bodies, FE meshes (beams, shells, solids), joints and
//! boundary-condition markers, colored by displacement, temperature, von Mises stress or scalar
//! field, with orbit / pan / zoom, highlighting and surface picking.
//!
//! The scene is projected on the CPU (in parallel) into screen-space triangles, analytic spheres
//! and depth-tested line segments, then rasterized on the GPU ([`super::view3d_gpu`], wgpu) or,
//! without one, by the software z-buffer rasterizer below. A frame whose inputs did not change is
//! not rebuilt: the last image is shown again.

use super::view3d_gpu::{self, GpuView};
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, Vec2};
use omp::assemble::{Anchor, LinkStyle, NodeSrc, TriSurf, Visual, qrot};
use omp::run::Snapshot;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, Weak};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Field {
    None,
    Displacement,
    Temperature,
    Stress,
    Scalar,
    /// |E| of electrostatics parts, per element
    EField,
    /// |B| of 3D magnetics domains (`CaseResult::mag_3d`)
    MagB,
}

/// Field component displayed for 3D magnetic domains (`CaseResult::mag_3d`).
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub enum Mag3dField {
    #[default]
    BMag,
    Bx,
    By,
    Bz,
    HMag,
    Hx,
    Hy,
    Hz,
    JMag,
    LossDensity,
    EnergyDensity,
    Phi,
}

impl Mag3dField {
    pub const ALL: [Mag3dField; 12] = [
        Mag3dField::BMag,
        Mag3dField::Bx,
        Mag3dField::By,
        Mag3dField::Bz,
        Mag3dField::HMag,
        Mag3dField::Hx,
        Mag3dField::Hy,
        Mag3dField::Hz,
        Mag3dField::JMag,
        Mag3dField::LossDensity,
        Mag3dField::EnergyDensity,
        Mag3dField::Phi,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Mag3dField::BMag => "|B| [T]",
            Mag3dField::Bx => "Bx [T]",
            Mag3dField::By => "By [T]",
            Mag3dField::Bz => "Bz [T]",
            Mag3dField::HMag => "|H| [A/m]",
            Mag3dField::Hx => "Hx [A/m]",
            Mag3dField::Hy => "Hy [A/m]",
            Mag3dField::Hz => "Hz [A/m]",
            Mag3dField::JMag => "|J| [A/m²]",
            Mag3dField::LossDensity => "loss density [W/m³]",
            Mag3dField::EnergyDensity => "energy density [J/m³]",
            Mag3dField::Phi => "φ [A]",
        }
    }

    pub fn signed(self) -> bool {
        matches!(
            self,
            Mag3dField::Bx
                | Mag3dField::By
                | Mag3dField::Bz
                | Mag3dField::Hx
                | Mag3dField::Hy
                | Mag3dField::Hz
                | Mag3dField::Phi
        )
    }

    pub fn available(self, fr: &omp::mag::viz::Mag3dFrame) -> bool {
        match self {
            Mag3dField::BMag => !fr.b_mag.is_empty(),
            Mag3dField::Bx => !fr.bx.is_empty(),
            Mag3dField::By => !fr.by.is_empty(),
            Mag3dField::Bz => !fr.bz.is_empty(),
            Mag3dField::HMag => !fr.h_mag.is_empty(),
            Mag3dField::Hx => !fr.hx.is_empty(),
            Mag3dField::Hy => !fr.hy.is_empty(),
            Mag3dField::Hz => !fr.hz.is_empty(),
            Mag3dField::JMag => !fr.j_mag.is_empty(),
            Mag3dField::LossDensity => !fr.loss_density.is_empty(),
            Mag3dField::EnergyDensity => !fr.energy_density.is_empty(),
            Mag3dField::Phi => !fr.phi.is_empty(),
        }
    }
}

/// Display options for 3D magnetic fields (`CaseResult::mag_3d`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Mag3dOpts {
    pub field: Mag3dField,
    /// Optional index into `Mag3dViz::domains` when selecting a specific 3D domain's field range.
    pub active_domain: Option<usize>,
    pub global_range: bool,
    pub show_surface: bool,
    pub skip_air_surface: bool,
    pub show_slice: bool,
    pub slice_axis: usize,
    pub slice_pos: f32,
    pub slice_alpha: f32,
    pub show_vectors: bool,
    /// Show H vector glyphs instead of B vector glyphs when H data is present.
    pub vector_h: bool,
    pub max_vectors: usize,
    /// Trace 3D bidirectional RK4 B-field streamlines seeded around magnets/coils/cores.
    pub show_streamlines: bool,
    /// Target number of streamline seed points (4..=120).
    pub n_streamlines: usize,
    /// Render a marching-tetrahedra |B| isosurface at `iso_frac * peak |B|`.
    pub show_isosurface: bool,
    /// Isosurface threshold fraction of peak |B| in (0.05..=0.95).
    pub iso_frac: f32,
    /// Isosurface opacity in (0.1..=1.0).
    pub iso_alpha: f32,
    /// Animate AC harmonic phase Re(B e^{jωt}) for harmonic 3D MQS frames.
    pub animate_harmonic: bool,
}

impl Default for Mag3dOpts {
    fn default() -> Self {
        Self {
            field: Mag3dField::BMag,
            active_domain: None,
            global_range: true,
            show_surface: true,
            skip_air_surface: true,
            show_slice: true,
            slice_axis: 2,
            slice_pos: 0.5,
            slice_alpha: 0.92,
            show_vectors: true,
            vector_h: false,
            max_vectors: 300,
            show_streamlines: false,
            n_streamlines: 24,
            show_isosurface: false,
            iso_frac: 0.35,
            iso_alpha: 0.55,
            animate_harmonic: false,
        }
    }
}

impl Mag3dOpts {
    /// Draws the complete 3D magnetics display controls (field selector, surface heatmap,
    /// cut slice plane, B/H vector glyphs, RK4 B-field streamlines, and |B| isosurface).
    #[allow(dead_code)]
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        self.ui_for(ui, None);
    }

    /// Draws 3D magnetic tet-mesh display controls without the flat field ComboBox
    /// (used below the unified nested component -> quantity dropdown in `MagOverlay3d`).
    pub fn ui_display_opts(&mut self, ui: &mut egui::Ui, m3d: Option<&omp::mag::viz::Mag3dViz>) {
        let fr0 = m3d
            .and_then(|m| {
                self.active_domain
                    .and_then(|i| m.domains.get(i))
                    .or_else(|| m.domains.first())
            })
            .and_then(|d| d.frames.first());
        ui.checkbox(&mut self.global_range, "global color range")
            .on_hover_text("Fix the color range across all frames instead of auto-ranging per frame");
        if fr0.is_some_and(|fr| fr.freq.is_some() && (!fr.bx_im.is_empty() || !fr.by_im.is_empty() || !fr.bz_im.is_empty())) {
            ui.checkbox(&mut self.animate_harmonic, "animate harmonic phase (AC)");
        }
        ui.checkbox(&mut self.show_surface, "surface heatmap");
        if self.show_surface {
            ui.checkbox(&mut self.skip_air_surface, "hide outer air boundary");
        }
        ui.checkbox(&mut self.show_slice, "cut slice plane");
        if self.show_slice {
            ui.horizontal(|ui| {
                ui.label("Axis");
                ui.selectable_value(&mut self.slice_axis, 0, "X");
                ui.selectable_value(&mut self.slice_axis, 1, "Y");
                ui.selectable_value(&mut self.slice_axis, 2, "Z");
            });
            ui.add(egui::Slider::new(&mut self.slice_pos, 0.02..=0.98).text("slice pos").max_decimals(2));
            ui.add(egui::Slider::new(&mut self.slice_alpha, 0.1..=1.0).text("opacity").max_decimals(2));
        }
        ui.checkbox(&mut self.show_vectors, "field vector glyphs");
        if self.show_vectors && fr0.is_none_or(|fr| !fr.hx.is_empty()) {
            ui.horizontal(|ui| {
                ui.label("Vector");
                ui.radio_value(&mut self.vector_h, false, "B");
                ui.radio_value(&mut self.vector_h, true, "H");
            });
        }
        ui.checkbox(&mut self.show_streamlines, "B-field streamlines (RK4)")
            .on_hover_text("Bidirectional RK4 magnetic flux streamlines seeded around magnets, coils, cores, and high-|B| zones");
        if self.show_streamlines {
            ui.add(egui::Slider::new(&mut self.n_streamlines, 6..=96).text("seeds"));
        }
        ui.checkbox(&mut self.show_isosurface, "|B| isosurface")
            .on_hover_text("Marching-tetrahedra constant-|B| contour surface at a fraction of peak |B|");
        if self.show_isosurface {
            ui.add(egui::Slider::new(&mut self.iso_frac, 0.05..=0.95).text("|B| / B_max").max_decimals(2));
            ui.add(egui::Slider::new(&mut self.iso_alpha, 0.1..=1.0).text("iso opacity").max_decimals(2));
        }
    }

    /// Context-aware 3D magnetics controls filtered by available fields in `m3d`.
    #[allow(dead_code)]
    pub fn ui_for(&mut self, ui: &mut egui::Ui, m3d: Option<&omp::mag::viz::Mag3dViz>) {
        let fr0 = m3d.and_then(|m| m.domains.first()).and_then(|d| d.frames.first());
        if let Some(fr) = fr0
            && !self.field.available(fr)
        {
            self.field = Mag3dField::BMag;
        }
        ui.horizontal(|ui| {
            ui.label("Field");
            egui::ComboBox::from_id_salt("mag3d_field")
                .selected_text(self.field.label())
                .width(150.0)
                .show_ui(ui, |ui| {
                    for &f in Mag3dField::ALL.iter() {
                        if fr0.is_none_or(|fr| f.available(fr)) {
                            ui.selectable_value(&mut self.field, f, f.label());
                        }
                    }
                });
        });
        self.ui_display_opts(ui, m3d);
    }
}

/// Sub-entity kind encoded in the top 4 bits of picking IDs (`0` keeps component IDs unchanged).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(u32)]
pub enum PickEntityKind {
    Component = 0,
    Face = 1,
    Edge = 2,
    Vertex = 3,
    Node = 4,
}

/// Decoded sub-entity pick result (`(kind << 28) | index`).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub struct PickSubId {
    pub kind: PickEntityKind,
    pub index: u32,
}

impl PickSubId {
    pub const fn new(kind: PickEntityKind, index: u32) -> Self {
        Self { kind, index }
    }

    pub const fn pack(self) -> u32 {
        ((self.kind as u32) << 28) | (self.index & 0x0FFF_FFFF)
    }

    pub fn unpack(raw: u32) -> Option<Self> {
        if raw == BG_ID || raw == u32::MAX {
            return None;
        }
        let kind = match raw >> 28 {
            0 => PickEntityKind::Component,
            1 => PickEntityKind::Face,
            2 => PickEntityKind::Edge,
            3 => PickEntityKind::Vertex,
            4 => PickEntityKind::Node,
            _ => return None,
        };
        Some(Self { kind, index: raw & 0x0FFF_FFFF })
    }
}

/// CAD/1D geometry preview rendered with shaded faces, crisp crease/B-rep edges, and vertices.
pub struct CadPreview<'a> {
    pub mesh: &'a omp::geom::PreviewMesh,
    pub base_color: Color32,
    pub face_colors: &'a [(u32, Color32)],
    pub highlight_faces: &'a [u32],
    pub highlight_edges: &'a [u32],
    pub highlight_vertices: &'a [u32],
    pub pick_mode: Option<PickEntityKind>,
    pub show_edges: bool,
    pub show_vertices: bool,
}

/// Component id of pixels without any surface (picking).
pub(super) const BG_ID: u32 = u32::MAX - 1;

pub struct View3D {
    pub yaw: f64,
    pub pitch: f64,
    pub dist: f64,
    pub target: [f64; 3],
    pub ortho: bool,
    pub field: Field,
    pub show_names: bool,
    pub fitted: bool,
    /// keep the camera centered on the model (vehicles, long travels)
    pub follow: bool,
    /// component the camera follows (None: the whole model); used while `follow` is on
    pub track: Option<u32>,
    /// color map of field coloring (None: the default blue–red map)
    pub cmap: Option<wbm::render::Colormap>,
    /// image of the software renderer
    pub tex: Option<egui::TextureHandle>,
    /// draw floors and vehicle terrains
    pub show_ground: bool,
    /// draw an axis arrow at each joint
    pub show_axes: bool,
    /// draw joints, motors, gears and belts as parts (revolute pin, motor housing and rotor, gear teeth, belt)
    pub show_glyphs: bool,
    /// smoothed corner normals (local frame) and bounding radius of rigid surface meshes
    pub(super) surf_cache: Mutex<HashMap<usize, (Weak<TriSurf>, Arc<SurfInfo>)>>,
    /// node → triangle adjacency of FE meshes, by triangle list (and node count)
    pub(super) adj_cache: Mutex<HashMap<usize, (Weak<Vec<[u32; 3]>>, usize, Arc<Adjacency>)>>,
    /// the frame shown last (reused while its inputs do not change)
    pub(super) frame: Option<Frame>,
    /// component and depth per pixel of the software renderer
    pub(super) cpu_pick: Option<CpuPick>,
    /// GPU render targets of this view
    pub(super) gpu: Option<GpuView>,
    /// the GPU renderer failed once: this view stays on the software renderer
    pub(super) gpu_failed: bool,
    /// time of the last camera motion (software rendering runs at a lower resolution meanwhile)
    pub(super) last_motion: f64,
    /// start screen position during box-select drag
    pub(super) box_start: Option<Pos2>,
    /// true once the user manually panned away from the fitted / orbit center; reset on Fit or double-click
    pub(super) user_panned: bool,
    /// display settings for 3D magnetic domains (`CaseResult::mag_3d`)
    pub mag3d: Mag3dOpts,
}

impl Default for View3D {
    fn default() -> Self {
        View3D {
            yaw: -0.9,
            pitch: 0.45,
            dist: 3.0,
            target: [0.0; 3],
            ortho: false,
            field: Field::Displacement,
            show_names: false,
            fitted: false,
            follow: false,
            track: None,
            cmap: None,
            tex: None,
            show_ground: true,
            show_axes: false,
            show_glyphs: true,
            surf_cache: Default::default(),
            adj_cache: Default::default(),
            frame: None,
            cpu_pick: None,
            gpu: None,
            gpu_failed: false,
            last_motion: f64::NEG_INFINITY,
            box_start: None,
            user_panned: false,
            mag3d: Mag3dOpts::default(),
        }
    }
}

/// What happened in the viewport during this frame.
#[derive(Default, Clone, Debug)]
pub struct ViewEvents {
    /// component under the cursor when clicked
    pub clicked: Option<u32>,
    /// sub-entity under the cursor when clicked (`Face`, `Edge`, `Vertex`, `Node`, or `Component`)
    pub clicked_sub: Option<PickSubId>,
    /// sub-entity currently hovered
    pub hovered_sub: Option<PickSubId>,
    pub clicked_empty: bool,
    /// world point under the cursor (on a drawn surface) and whether the primary button is down
    pub hover_point: Option<[f64; 3]>,
    pub dragging_primary: bool,
    pub hovered: bool,
    /// completed screen-space box selection rectangle (when `DrawOpts::box_select` is true)
    pub box_selected: Option<Rect>,
    /// `pick_points` IDs falling inside `box_selected`
    pub box_selected_ids: Vec<u32>,
}

#[derive(Clone, Copy)]
pub(super) struct Cam {
    pub(super) eye: [f64; 3],
    pub(super) r: [f64; 3],
    pub(super) u: [f64; 3],
    pub(super) f: [f64; 3],
    pub(super) focal: f64,
    pub(super) ortho: bool,
    pub(super) ortho_scale: f64,
    pub(super) ortho_inv_far: f64,
    /// screen position of the view axis (the center of `view`)
    pub(super) c: Pos2,
    /// the viewport (points)
    pub(super) view: Rect,
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
fn norm(a: [f64; 3]) -> [f64; 3] {
    let l = dot(a, a).sqrt().max(1e-300);
    [a[0] / l, a[1] / l, a[2] / l]
}
fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

impl Cam {
    /// screen position and depth
    fn p(&self, w: [f64; 3]) -> Option<(Pos2, f64)> {
        let d = sub(w, self.eye);
        let z = dot(d, self.f);
        if z < 1e-6 {
            return None;
        }
        let x = dot(d, self.r);
        let y = dot(d, self.u);
        if self.ortho {
            Some((Pos2::new((self.c.x as f64 + x * self.ortho_scale) as f32, (self.c.y as f64 - y * self.ortho_scale) as f32), z))
        } else {
            Some((Pos2::new((self.c.x as f64 + x / z * self.focal) as f32, (self.c.y as f64 - y / z * self.focal) as f32), z))
        }
    }
    /// depth along the view axis
    fn depth(&self, w: [f64; 3]) -> f64 {
        dot(sub(w, self.eye), self.f)
    }
    /// Whether a sphere around `w` can be seen (false only if it lies wholly outside the view frustum).
    fn visible(&self, w: [f64; 3], rad: f64) -> bool {
        let d = sub(w, self.eye);
        let (x, y, z) = (dot(d, self.r), dot(d, self.u), dot(d, self.f));
        if z + rad < NEAR {
            return false;
        }
        if self.ortho {
            let hx = (self.view.width() as f64 * 0.5 + 4.0) / self.ortho_scale;
            let hy = (self.view.height() as f64 * 0.5 + 4.0) / self.ortho_scale;
            return x.abs() <= hx + rad && y.abs() <= hy + rad;
        }
        // side planes through the eye (a few pixels of margin)
        let tx = (self.view.width() as f64 * 0.5 + 4.0) / self.focal;
        let ty = (self.view.height() as f64 * 0.5 + 4.0) / self.focal;
        let inside = |s: f64, t: f64| (s - z * t) / (1.0 + t * t).sqrt() <= rad;
        inside(x, tx) && inside(-x, tx) && inside(y, ty) && inside(-y, ty)
    }
    /// World point at depth `z` on the view ray through the screen point `p`.
    fn unproject(&self, p: Pos2, z: f64) -> [f64; 3] {
        if self.ortho {
            let (x, y) = ((p.x - self.c.x) as f64 / self.ortho_scale, (self.c.y - p.y) as f64 / self.ortho_scale);
            return add(self.eye, add(scale(self.r, x), add(scale(self.u, y), scale(self.f, z))));
        }
        let (x, y) = ((p.x - self.c.x) as f64 / self.focal, (self.c.y - p.y) as f64 / self.focal);
        add(self.eye, scale(add(self.f, add(scale(self.r, x), scale(self.u, y))), z))
    }
}

/// Blue → cyan → green → yellow → red colormap, t in [0, 1].
pub fn colormap(t: f32) -> Color32 {
    let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
    let stops: [(f32, [f32; 3]); 5] = [(0.0, [0.19, 0.25, 0.75]), (0.25, [0.15, 0.65, 0.85]), (0.5, [0.35, 0.80, 0.35]), (0.75, [0.95, 0.80, 0.20]), (1.0, [0.85, 0.20, 0.15])];
    for w in stops.windows(2) {
        if t <= w[1].0 {
            let s = (t - w[0].0) / (w[1].0 - w[0].0);
            let c = [0, 1, 2].map(|i| ((w[0].1[i] + s * (w[1].1[i] - w[0].1[i])) * 255.0) as u8);
            return Color32::from_rgb(c[0], c[1], c[2]);
        }
    }
    Color32::from_rgb(217, 51, 38)
}

/// A projected triangle: screen points, camera depths and colors (already shaded) per vertex.
pub(super) struct Tri {
    pub(super) p: [Pos2; 3],
    pub(super) d: [f32; 3],
    pub(super) colors: [Color32; 3],
    pub(super) comp: u32,
    /// drawn alpha-blended (after the opaque surfaces, no depth write) with the colors' alpha
    pub(super) blend: bool,
}

/// Near clipping distance of the camera.
const NEAR: f64 = 0.02;

/// A sphere drawn analytically (ray–sphere intersection per pixel) instead of as triangles:
/// models with thousands of spheres (granular beds, particle clouds) stay responsive.
pub(super) struct Sphere {
    /// center in camera coordinates (right, up, forward)
    pub(super) c: [f32; 3],
    pub(super) r: f32,
    /// screen bounds (points)
    pub(super) bounds: Rect,
    /// body axes in camera coordinates (octant bands show the rotation)
    pub(super) axes: [[f32; 3]; 3],
    /// unshaded colors of the alternating octants (0..255)
    pub(super) colors: [[f32; 3]; 2],
    pub(super) comp: u32,
}

impl Sphere {
    /// Nearest intersection with the view ray (x, y, 1): depth and the vector from the center.
    #[inline]
    fn hit(&self, x: f32, y: f32) -> Option<(f32, [f32; 3])> {
        let c = self.c;
        let a = x * x + y * y + 1.0;
        let k = (x * c[0] + y * c[1] + c[2]) / a;
        // offset of the closest point of the ray from the center (stable for small, far spheres)
        let o = [k * x - c[0], k * y - c[1], k - c[2]];
        let h = self.r * self.r - (o[0] * o[0] + o[1] * o[1] + o[2] * o[2]);
        if h < 0.0 {
            return None;
        }
        let dt = (h / a).sqrt();
        Some((k - dt, [o[0] - dt * x, o[1] - dt * y, o[2] - dt]))
    }
    /// Nearest intersection with a parallel ray `(x, y, z)` in orthographic mode.
    #[inline]
    fn hit_ortho(&self, x: f32, y: f32) -> Option<(f32, [f32; 3])> {
        let dx = x - self.c[0];
        let dy = y - self.c[1];
        let h = self.r * self.r - (dx * dx + dy * dy);
        if h < 0.0 {
            return None;
        }
        let dt = h.sqrt();
        Some((self.c[2] - dt, [dx, dy, -dt]))
    }
}

/// A depth-tested line segment with round ends (a dot when both ends coincide).
pub(super) struct Seg {
    /// end points (points) and their camera depths
    pub(super) a: Pos2,
    pub(super) b: Pos2,
    pub(super) za: f32,
    pub(super) zb: f32,
    /// half width (points)
    pub(super) r: f32,
    /// unmultiplied sRGB color and alpha
    pub(super) rgba: [u8; 4],
    /// packed pick id (`u32::MAX` when unpickable)
    pub(super) id: u32,
}

fn shade_k(n: [f64; 3], light: [f64; 3]) -> f64 {
    let n = norm(n);
    let d = dot(n, light).abs();
    // diffuse + a little specular highlight
    0.32 + 0.6 * d + 0.12 * d.powi(24)
}

fn mul(c: Color32, k: f64) -> Color32 {
    let f = |x: u8| ((x as f64) * k).clamp(0.0, 255.0) as u8;
    let [r, g, b, a] = c.to_srgba_unmultiplied();
    Color32::from_rgba_unmultiplied(f(r), f(g), f(b), a)
}

/// Node → triangle adjacency of a triangle mesh (compressed rows).
pub(super) struct Adjacency {
    start: Vec<u32>,
    list: Vec<u32>,
}

fn adjacency(n: usize, tris: &[[u32; 3]]) -> Adjacency {
    let mut start = vec![0u32; n + 1];
    for t in tris {
        for &k in t {
            if (k as usize) < n {
                start[k as usize + 1] += 1;
            }
        }
    }
    for i in 0..n {
        start[i + 1] += start[i];
    }
    let mut fill = start.clone();
    let mut list = vec![0u32; start[n] as usize];
    for (i, t) in tris.iter().enumerate() {
        for &k in t {
            if (k as usize) < n {
                list[fill[k as usize] as usize] = i as u32;
                fill[k as usize] += 1;
            }
        }
    }
    Adjacency { start, list }
}

/// Smoothed corner normals and bounding radius of a rigid surface (local frame).
pub(super) struct SurfInfo {
    normals: Vec<[[f64; 3]; 3]>,
    radius: f64,
}

/// Per-corner normals of a triangle mesh, smoothed across edges whose dihedral angle is
/// below ~40° (sharp feature edges stay crisp).
pub fn corner_normals(pos: &[[f64; 3]], tris: &[[u32; 3]]) -> Vec<[[f64; 3]; 3]> {
    corner_normals_with(pos, tris, &adjacency(pos.len(), tris))
}

fn corner_normals_with(pos: &[[f64; 3]], tris: &[[u32; 3]], adj: &Adjacency) -> Vec<[[f64; 3]; 3]> {
    let face = |t: &[u32; 3]| cross(sub(pos[t[1] as usize], pos[t[0] as usize]), sub(pos[t[2] as usize], pos[t[0] as usize]));
    let corners = |(i, t): (usize, &[u32; 3]), fnorm: &[[f64; 3]], unit: &[[f64; 3]]| {
        let ni = unit[i];
        t.map(|k| {
            let mut acc = [0.0; 3];
            if let (Some(a), Some(b)) = (adj.start.get(k as usize), adj.start.get(k as usize + 1)) {
                for &j in &adj.list[*a as usize..*b as usize] {
                    if dot(ni, unit[j as usize]) > 0.76 {
                        acc = add(acc, fnorm[j as usize]);
                    }
                }
            }
            if dot(acc, acc) > 0.0 { norm(acc) } else { ni }
        })
    };
    if tris.len() > 20_000 {
        let fnorm: Vec<[f64; 3]> = tris.par_iter().map(face).collect();
        let unit: Vec<[f64; 3]> = fnorm.par_iter().map(|n| norm(*n)).collect();
        tris.par_iter().enumerate().map(|x| corners(x, &fnorm, &unit)).collect()
    } else {
        let fnorm: Vec<[f64; 3]> = tris.iter().map(face).collect();
        let unit: Vec<[f64; 3]> = fnorm.iter().map(|n| norm(*n)).collect();
        tris.iter().enumerate().map(|x| corners(x, &fnorm, &unit)).collect()
    }
}

/// Projected scene: what the rasterizers draw, plus the labels, value-tag anchors and overlay
/// markers drawn on top by egui.
pub(super) struct Scene<'a> {
    pub(super) cam: &'a Cam,
    pub(super) tris: Vec<Tri>,
    pub(super) spheres: Vec<Sphere>,
    pub(super) segs: Vec<Seg>,
    /// markers drawn over the image (no depth test)
    overlay: Vec<(Vec<Pos2>, Stroke)>,
    labels: Vec<(Pos2, String, Color32)>,
    /// screen anchor of each component (for value tags), first one wins
    anchors: Vec<(u32, Pos2)>,
    pub(super) light: [f64; 3],
    comp: u32,
    /// triangles whose colors carry alpha are drawn translucent (set while building colored surfaces)
    blend: bool,
}

/// Runs `f(scene, i)` for i in 0..n, in parallel chunks of at least `grain` items each drawing
/// into its own scene; the parts are appended in order (the result is the same as a serial run).
fn par_build<'a, F>(sc: &mut Scene<'a>, n: usize, grain: usize, f: F)
where
    F: Fn(&mut Scene<'a>, usize) + Sync,
{
    if n <= grain {
        for i in 0..n {
            f(sc, i);
        }
        return;
    }
    let chunk = (n / (rayon::current_num_threads() * 4)).max(grain);
    let base = &*sc;
    let parts: Vec<Scene<'a>> = (0..n.div_ceil(chunk))
        .into_par_iter()
        .map(|c| {
            let mut s = base.sub();
            for i in c * chunk..((c + 1) * chunk).min(n) {
                f(&mut s, i);
            }
            s
        })
        .collect();
    for p in parts {
        sc.append(p);
    }
}

impl<'a> Scene<'a> {
    fn new(cam: &'a Cam, light: [f64; 3]) -> Self {
        Scene { cam, tris: vec![], spheres: vec![], segs: vec![], overlay: vec![], labels: vec![], anchors: vec![], light, comp: u32::MAX, blend: false }
    }
    /// An empty scene with the same camera, light and component.
    fn sub(&self) -> Scene<'a> {
        Scene { comp: self.comp, blend: self.blend, ..Scene::new(self.cam, self.light) }
    }
    fn append(&mut self, o: Scene<'a>) {
        self.tris.extend(o.tris);
        self.spheres.extend(o.spheres);
        self.segs.extend(o.segs);
        self.overlay.extend(o.overlay);
        self.labels.extend(o.labels);
        self.anchors.extend(o.anchors);
    }
    fn shade(&self, c: Color32, n: [f64; 3]) -> Color32 {
        mul(c, shade_k(n, self.light))
    }
    fn tri(&mut self, a: [f64; 3], b: [f64; 3], c: [f64; 3], col: Color32, shaded: bool) {
        let color = if shaded { self.shade(col, cross(sub(b, a), sub(c, a))) } else { col };
        self.push_clipped([a, b, c], [color; 3]);
    }
    /// Adds an analytic sphere with orientation `q`. False if it reaches the near plane (the
    /// caller then draws it as triangles, which are clipped). Spheres outside the view are dropped.
    fn sphere(&mut self, center: [f64; 3], radius: f64, q: [f64; 4], colors: [Color32; 2]) -> bool {
        let cam = self.cam;
        let to_cam = |v: [f64; 3]| [dot(v, cam.r), dot(v, cam.u), dot(v, cam.f)];
        let c = to_cam(sub(center, cam.eye));
        if c[2] + radius < NEAR {
            return true;
        }
        if c[2] - radius < NEAR {
            return false;
        }
        let ((x0, x1), (y0, y1)) = if cam.ortho {
            (((c[0] - radius) * cam.ortho_scale, (c[0] + radius) * cam.ortho_scale), ((c[1] - radius) * cam.ortho_scale, (c[1] + radius) * cam.ortho_scale))
        } else {
            // exact extent of the projected sphere along one screen axis (tangent planes)
            let den = c[2] * c[2] - radius * radius;
            let extent = |v: f64| {
                let s = radius * (v * v + den).max(0.0).sqrt();
                ((v * c[2] - s) / den * cam.focal, (v * c[2] + s) / den * cam.focal)
            };
            (extent(c[0]), extent(c[1]))
        };
        let bounds = Rect::from_min_max(Pos2::new(cam.c.x + x0 as f32, cam.c.y - y1 as f32), Pos2::new(cam.c.x + x1 as f32, cam.c.y - y0 as f32));
        if !bounds.intersects(cam.view) {
            return true;
        }
        let axes = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].map(|e| to_cam(qrot(q, e)).map(|v| v as f32));
        let colors = colors.map(|k| [k.r() as f32, k.g() as f32, k.b() as f32]);
        self.spheres.push(Sphere { c: c.map(|v| v as f32), r: radius as f32, bounds, axes, colors, comp: self.comp });
        true
    }
    /// smooth-shaded triangle: per-vertex normals and colors
    fn tri_smooth(&mut self, v: [[f64; 3]; 3], n: [[f64; 3]; 3], cols: [Color32; 3]) {
        let colors = [0, 1, 2].map(|i| mul(cols[i], shade_k(n[i], self.light)));
        self.push_clipped(v, colors);
    }
    fn push_tri(&mut self, p: [(Pos2, f64); 3], colors: [Color32; 3]) {
        self.tris.push(Tri { p: p.map(|x| x.0), d: p.map(|x| x.1 as f32), colors, comp: self.comp, blend: self.blend && colors.iter().any(|c| c.a() < 255) });
    }
    /// Projects a triangle (colors already shaded) into the scene, clipped against the near plane:
    /// a large triangle (the floor) that reaches behind the camera keeps its visible part instead of
    /// being dropped whole.
    fn push_clipped(&mut self, v: [[f64; 3]; 3], colors: [Color32; 3]) {
        let z = v.map(|p| self.cam.depth(p));
        if z.iter().all(|z| *z >= NEAR) {
            if let (Some(pa), Some(pb), Some(pc)) = (self.cam.p(v[0]), self.cam.p(v[1]), self.cam.p(v[2])) {
                self.push_tri([pa, pb, pc], colors);
            }
            return;
        }
        if z.iter().all(|z| *z < NEAR) {
            return;
        }
        // Sutherland-Hodgman against z = NEAR (world point, color)
        let lerp = |a: Color32, b: Color32, t: f64| {
            let (a, b) = (a.to_array(), b.to_array());
            Color32::from_rgba_premultiplied(
                (a[0] as f64 + (b[0] as f64 - a[0] as f64) * t) as u8,
                (a[1] as f64 + (b[1] as f64 - a[1] as f64) * t) as u8,
                (a[2] as f64 + (b[2] as f64 - a[2] as f64) * t) as u8,
                (a[3] as f64 + (b[3] as f64 - a[3] as f64) * t) as u8,
            )
        };
        let mut poly: Vec<([f64; 3], Color32)> = vec![];
        for i in 0..3 {
            let j = (i + 1) % 3;
            let (zi, zj) = (z[i], z[j]);
            if zi >= NEAR {
                poly.push((v[i], colors[i]));
            }
            if (zi >= NEAR) != (zj >= NEAR) {
                let t = (NEAR - zi) / (zj - zi);
                poly.push((add(v[i], scale(sub(v[j], v[i]), t)), lerp(colors[i], colors[j], t)));
            }
        }
        for k in 1..poly.len().saturating_sub(1) {
            let (a, b, c) = (poly[0], poly[k], poly[k + 1]);
            if let (Some(pa), Some(pb), Some(pc)) = (self.cam.p(a.0), self.cam.p(b.0), self.cam.p(c.0)) {
                self.push_tri([pa, pb, pc], [a.1, b.1, c.1]);
            }
        }
    }
    fn quad_smooth(&mut self, v: [[f64; 3]; 4], n: [[f64; 3]; 4], col: Color32) {
        self.tri_smooth([v[0], v[1], v[2]], [n[0], n[1], n[2]], [col; 3]);
        self.tri_smooth([v[0], v[2], v[3]], [n[0], n[2], n[3]], [col; 3]);
    }
    fn quad(&mut self, a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3], col: Color32) {
        self.tri(a, b, c, col, true);
        self.tri(a, c, d, col, true);
    }
    /// Depth-tested polyline (one point, or two equal ones: a dot of the stroke's width).
    fn line(&mut self, pts: &[[f64; 3]], stroke: Stroke) {
        self.line_id(pts, stroke, u32::MAX);
    }
    fn line_id(&mut self, pts: &[[f64; 3]], stroke: Stroke, id: u32) {
        let rgba = stroke.color.to_srgba_unmultiplied();
        let half = stroke.width * 0.5;
        if pts.len() == 1 {
            self.seg(pts[0], pts[0], half, rgba, id);
        }
        for w in pts.windows(2) {
            self.seg(w[0], w[1], half, rgba, id);
        }
    }
    fn seg(&mut self, a: [f64; 3], b: [f64; 3], half: f32, rgba: [u8; 4], id: u32) {
        let cam = self.cam;
        let (za, zb) = (cam.depth(a), cam.depth(b));
        if za < NEAR && zb < NEAR {
            return;
        }
        // the part in front of the near plane
        let cut = |p: [f64; 3], q: [f64; 3], zp: f64, zq: f64| add(p, scale(sub(q, p), (NEAR - zp) / (zq - zp)));
        let (a, b) = if za < NEAR {
            (cut(a, b, za, zb), b)
        } else if zb < NEAR {
            (a, cut(b, a, zb, za))
        } else {
            (a, b)
        };
        let (Some(pa), Some(pb)) = (cam.p(a), cam.p(b)) else { return };
        // translucent strokes keep the density of the former overlapping-disc rasterizer
        let alpha = if rgba[3] < 255 && pa.0.distance(pb.0) > 1e-3 {
            let x = rgba[3] as f32 / 255.0;
            ((1.0 - (1.0 - x) * (1.0 - x)) * 255.0).round() as u8
        } else {
            rgba[3]
        };
        self.segs.push(Seg { a: pa.0, b: pb.0, za: pa.1 as f32, zb: pb.1 as f32, r: half, rgba: [rgba[0], rgba[1], rgba[2], alpha], id });
    }
}

fn anchor_world(a: &Anchor, snap: &Snapshot) -> [f64; 3] {
    if a.body < 0 {
        return a.local;
    }
    match snap.bodies.get(a.body as usize) {
        Some(b) => add([b[0], b[1], b[2]], qrot([b[3], b[4], b[5], b[6]], a.local)),
        None => a.local,
    }
}

/// Node position of a mesh visual (local index k).
fn mesh_node(snap: &Snapshot, src: NodeSrc, nodes: &[i32], k: u32) -> [f64; 3] {
    let id = nodes.get(k as usize).copied().unwrap_or(0).max(0) as usize;
    match src {
        NodeSrc::Global => snap.nodes.get(id).map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]).unwrap_or([0.0; 3]),
        NodeSrc::Mp(m) => snap.mp.get(m).and_then(|v| v.get(id)).map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]).unwrap_or([0.0; 3]),
    }
}

/// Bounding box of everything drawable.
pub fn bbox(visuals: &[Visual], snap: &Snapshot) -> ([f64; 3], [f64; 3]) {
    bbox_iter(visuals.iter(), snap)
}

fn bbox_iter_opt<'v>(visuals: impl Iterator<Item = &'v Visual>, snap: &Snapshot) -> Option<([f64; 3], [f64; 3])> {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut addp = |p: [f64; 3], r: f64| {
        if !p.iter().all(|v| v.is_finite()) {
            return;
        }
        for k in 0..3 {
            lo[k] = lo[k].min(p[k] - r);
            hi[k] = hi[k].max(p[k] + r);
        }
    };
    for v in visuals {
        match v {
            Visual::Body { id, dims, shape, surf, .. } => {
                if let Some(b) = snap.bodies.get(*id as usize) {
                    let pos = [b[0], b[1], b[2]];
                    if let Some(s) = surf
                        && !s.verts.is_empty()
                    {
                        let q = [b[3], b[4], b[5], b[6]];
                        for p in &s.verts {
                            addp(add(pos, qrot(q, [p[0] as f64, p[1] as f64, p[2] as f64])), 0.0);
                        }
                    } else {
                        let r = if *shape == 0 || *shape == 3 { dims[0].max(dims[1]).max(dims[2]) * 0.6 } else { dims[0].max(dims[1]) * 0.6 };
                        addp(pos, r);
                    }
                }
            }
            Visual::Mesh { src, nodes, .. } => {
                for k in 0..nodes.len() as u32 {
                    addp(mesh_node(snap, *src, nodes, k), 0.0);
                }
            }
            Visual::Link { a, b, .. } => {
                addp(anchor_world(a, snap), 0.0);
                addp(anchor_world(b, snap), 0.0);
            }
            Visual::Joint { at, .. } | Visual::Marker { at, .. } => addp(anchor_world(at, snap), 0.0),
            Visual::Glyph { at, first, glyph, .. } => {
                addp(anchor_world(at, snap), 0.0);
                addp(anchor_world(first, snap), glyph.r[0].max(glyph.r[1]));
            }
            Visual::Particles { cloud, radius, .. } => {
                for q in snap.particles.get(*cloud).map(|v| v.as_slice()).unwrap_or(&[]) {
                    addp([q[0] as f64, q[1] as f64, q[2] as f64], *radius);
                }
            }
            _ => {}
        }
    }
    lo[0].is_finite().then_some((lo, hi))
}

fn bbox_iter<'v>(visuals: impl Iterator<Item = &'v Visual>, snap: &Snapshot) -> ([f64; 3], [f64; 3]) {
    bbox_iter_opt(visuals, snap).unwrap_or(([-1.0; 3], [1.0; 3]))
}

/// Options of one draw call.
#[derive(Default)]
pub struct DrawOpts<'a> {
    /// undeformed state for displacement coloring
    pub reference: Option<&'a Snapshot>,
    /// temperature range for coloring
    pub t_range: (f32, f32),
    pub overlay: String,
    /// highlighted components
    pub highlight: Vec<u32>,
    /// extra colored points (e.g. painted connection areas): position, color, radius px
    pub points: Vec<([f64; 3], Color32, f32)>,
    /// orbit with the right button (left button paints)
    pub paint_mode: bool,
    pub hint: Option<String>,
    /// value tags drawn at a component's location (None or not drawn: listed in the corner)
    pub tags: Vec<(Option<u32>, String, Color32)>,
    /// components drawn in a fixed color (e.g. colored by a result quantity)
    pub comp_colors: Vec<(u32, Color32)>,
    /// extra legend (label, min, max) for quantity coloring
    pub legend: Option<(String, f32, f32)>,
    /// name of the scalar node field (legend of Field::Scalar)
    pub field_label: String,
    /// vectors: application point, vector (world units), color, double head (moments)
    pub arrows: Vec<([f64; 3], [f64; 3], Color32, bool)>,
    /// colored surfaces (fields on cut planes / boundaries): vertices, triangles, per-vertex
    /// colors (fully transparent = not drawn; partly transparent = drawn translucent, blended over
    /// the opaque surfaces) and whether to shade them
    pub surfaces: Vec<(Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<Color32>, bool)>,
    /// 3D line segments (outlines)
    pub lines3d: Vec<([f64; 3], [f64; 3], Color32)>,
    /// mesh coloring by caller-supplied values (replaces the `field` coloring of meshes)
    pub values: Option<&'a NodeValues>,
    /// extra extent of the scene (e.g. CFD domain boxes) for fitting the camera and the ground grid
    pub bounds: Option<([f64; 3], [f64; 3])>,
    /// smooth-shaded surfaces (e.g. isosurfaces): vertices, triangles, per-vertex colors and normals
    pub meshes: Vec<(Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<Color32>, Vec<[f64; 3]>)>,
    /// depth-tested, blended dots (tracer particles, point clouds): position, color (alpha blends), diameter px
    pub dots: Vec<([f64; 3], Color32, f32)>,
    /// 3D polylines with a width: points, color, width px
    pub polylines: Vec<(Vec<[f64; 3]>, Color32, f32)>,
    /// further legends (label, min, max) in the colormap of the view, stacked to the left of the first one
    pub legends: Vec<(String, f32, f32)>,
    /// an animation is playing (the software renderer then trades resolution for frame rate)
    pub animating: bool,
    /// rigid bodies colored by a field around them (e.g. the flow on the surface of immersed bodies)
    pub paint: Option<&'a BodyPaint>,
    /// CAD / 1D geometry preview (shaded faces, B-rep/crease edges, vertices)
    pub cad_preview: Option<&'a CadPreview<'a>>,
    /// pickable 3D points (vertices or mesh nodes) with packed `PickSubId`
    pub pick_points: &'a [([f64; 3], u32)],
    /// primary drag draws a screen-space box selection rectangle (orbit moves to right-drag)
    pub box_select: bool,
    /// preferred orbit pivot (e.g. center of evaluated / imported geometry) used unless manually panned
    pub orbit_center: Option<[f64; 3]>,
    /// 3D magnetic domain fields (`CaseResult::mag_3d`) and active frame index
    pub mag_3d: Option<&'a omp::mag::viz::Mag3dViz>,
    pub mag_3d_frame: usize,
    /// Optional harmonic phase angle [rad] for animating 3D harmonic MQS fields
    pub mag_3d_phase: Option<f32>,
}

/// Rigid-body surfaces colored by a field around them, point by point (e.g. the pressure of the fluid on the bodies
/// immersed in a CFD domain). Large faces are subdivided so the colors follow the field.
pub struct BodyPaint {
    /// bodies (snapshot index) to color
    pub bodies: HashSet<i32>,
    /// longest edge of the colored triangles [m] (the resolution of the field)
    pub step: f64,
    /// color at a world point of a surface with its unit normal (either side; None: the body's own color there)
    pub color: Box<dyn Fn([f64; 3], [f64; 3]) -> Option<Color32> + Send + Sync>,
    /// changes with everything the colors depend on (image cache)
    pub key: u64,
}

/// Triangles (world corners and normals) of a body visual for [`BodyPaint`]: the primitives tessellated, faces cut
/// into pieces no longer than `step` where that matters (flat box faces, cylinder sides).
#[allow(clippy::too_many_arguments)]
fn body_tris(shape: u8, dims: [f64; 3], surf: Option<&TriSurf>, info: Option<&SurfInfo>, q: [f64; 4], w: &dyn Fn([f64; 3]) -> [f64; 3], px: f64, step: f64) -> Vec<([[f64; 3]; 3], [[f64; 3]; 3])> {
    let mut out = vec![];
    let cuts = |len: f64| ((len / step.max(1e-12)).ceil() as usize).clamp(1, 24);
    let mut quad = |v: [[f64; 3]; 4], n: [[f64; 3]; 4]| {
        out.push(([v[0], v[1], v[2]], [n[0], n[1], n[2]]));
        out.push(([v[0], v[2], v[3]], [n[0], n[2], n[3]]));
    };
    match shape {
        0 => {
            let h = dims.map(|d| 0.5 * d);
            // each face: axis a fixed at ±h, cut along the two others
            for a in 0..3 {
                let (b, c) = ((a + 1) % 3, (a + 2) % 3);
                let (nb, nc) = (cuts(dims[b]), cuts(dims[c]));
                for sg in [-1.0, 1.0] {
                    let mut nl = [0.0; 3];
                    nl[a] = sg;
                    let n = qrot(q, nl);
                    let at = |i: usize, j: usize| {
                        let mut l = [0.0; 3];
                        l[a] = sg * h[a];
                        l[b] = -h[b] + dims[b] * i as f64 / nb as f64;
                        l[c] = -h[c] + dims[c] * j as f64 / nc as f64;
                        w(l)
                    };
                    for i in 0..nb {
                        for j in 0..nc {
                            quad([at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)], [n; 4]);
                        }
                    }
                }
            }
        }
        1 | 3 | 5 => {
            let s = if shape == 3 { dims } else { [dims[0].max(1e-9); 3] };
            let nu = facets(px, 4, 12, 40).max(cuts(std::f64::consts::TAU * s[0].max(s[1])).next_multiple_of(4)).min(64);
            let nv = nu / 2;
            let loc = |i: usize, j: usize| {
                let th = std::f64::consts::TAU * i as f64 / nu as f64;
                let ph = std::f64::consts::PI * j as f64 / nv as f64;
                [ph.sin() * th.cos(), ph.sin() * th.sin(), ph.cos()]
            };
            let pt = |i: usize, j: usize| {
                let u = loc(i, j);
                w([s[0] * u[0], s[1] * u[1], s[2] * u[2]])
            };
            let nrm = |i: usize, j: usize| {
                let u = loc(i, j);
                norm(qrot(q, [u[0] / s[0], u[1] / s[1], u[2] / s[2]]))
            };
            for i in 0..nu {
                for j in 0..nv {
                    quad([pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1)], [nrm(i, j), nrm(i + 1, j), nrm(i + 1, j + 1), nrm(i, j + 1)]);
                }
            }
        }
        2 => {
            let (rr, len, ax) = (dims[0], dims[1], dims[2] as usize);
            let map = |v: [f64; 3]| -> [f64; 3] {
                match ax {
                    0 => [v[2], v[0], v[1]],
                    1 => [v[1], v[2], v[0]],
                    _ => v,
                }
            };
            let ns = facets(px, 8, 16, 48).max(cuts(std::f64::consts::TAU * rr).next_multiple_of(8)).min(64);
            let (nh, nr) = (cuts(len), cuts(rr));
            let th = |i: usize| std::f64::consts::TAU * i as f64 / ns as f64;
            let pt = |i: usize, r: f64, z: f64| w(map([r * th(i).cos(), r * th(i).sin(), z]));
            let nrm = |i: usize| qrot(q, map([th(i).cos(), th(i).sin(), 0.0]));
            for i in 0..ns {
                for k in 0..nh {
                    let (z0, z1) = (-0.5 * len + len * k as f64 / nh as f64, -0.5 * len + len * (k + 1) as f64 / nh as f64);
                    quad([pt(i, rr, z0), pt(i + 1, rr, z0), pt(i + 1, rr, z1), pt(i, rr, z1)], [nrm(i), nrm(i + 1), nrm(i + 1), nrm(i)]);
                }
                // end caps in rings
                for sg in [-1.0, 1.0] {
                    let n = qrot(q, map([0.0, 0.0, sg]));
                    let z = sg * 0.5 * len;
                    for k in 0..nr {
                        let (r0, r1) = (rr * k as f64 / nr as f64, rr * (k + 1) as f64 / nr as f64);
                        quad([pt(i, r0, z), pt(i, r1, z), pt(i + 1, r1, z), pt(i + 1, r0, z)], [n; 4]);
                    }
                }
            }
        }
        _ => {
            if let (Some(s), Some(info)) = (surf, info) {
                let pos: Vec<[f64; 3]> = s.verts.iter().map(|p| w([p[0] as f64, p[1] as f64, p[2] as f64])).collect();
                for (t, n) in s.tris.iter().zip(&info.normals) {
                    out.push((t.map(|k| pos[k as usize]), n.map(|n| norm(qrot(q, n)))));
                }
            }
        }
    }
    out
}

/// Draws triangles colored by a [`BodyPaint`] (`col` where it gives no color), cut into pieces no longer than its step.
fn paint_tris(sc: &mut Scene<'_>, tris: &[([[f64; 3]; 3], [[f64; 3]; 3])], paint: &BodyPaint, col: Color32) {
    par_build(sc, tris.len(), 512, |sc, ti| {
        let (v, n) = tris[ti];
        let edge = (0..3).map(|k| dot(sub(v[(k + 1) % 3], v[k]), sub(v[(k + 1) % 3], v[k])).sqrt()).fold(0.0, f64::max);
        let m = ((edge / paint.step.max(1e-12)).ceil() as usize).clamp(1, 16);
        // corners of the sub-triangles: (i, j) with i + j <= m, barycentric (1 - a - b, a, b)
        let idx = |i: usize, j: usize| i * (m + 1) - i * i.saturating_sub(1) / 2 + j;
        let mut pts: Vec<([f64; 3], [f64; 3], Color32)> = Vec::with_capacity((m + 1) * (m + 2) / 2);
        for i in 0..=m {
            for j in 0..=m - i {
                let (a, b) = (i as f64 / m as f64, j as f64 / m as f64);
                let c = 1.0 - a - b;
                let p = [0, 1, 2].map(|k| c * v[0][k] + a * v[1][k] + b * v[2][k]);
                let nn = norm([0, 1, 2].map(|k| c * n[0][k] + a * n[1][k] + b * n[2][k]));
                pts.push((p, nn, (paint.color)(p, nn).unwrap_or(col)));
            }
        }
        debug_assert_eq!(idx(m, 0), pts.len() - 1);
        let tri = |sc: &mut Scene<'_>, a: usize, b: usize, c: usize| {
            let (pa, pb, pc) = (pts[a], pts[b], pts[c]);
            sc.tri_smooth([pa.0, pb.0, pc.0], [pa.1, pb.1, pc.1], [pa.2, pb.2, pc.2]);
        };
        for i in 0..m {
            for j in 0..m - i {
                tri(sc, idx(i, j), idx(i + 1, j), idx(i, j + 1));
                if j + 1 < m - i {
                    tri(sc, idx(i + 1, j), idx(i + 1, j + 1), idx(i, j + 1));
                }
            }
        }
    });
}

fn bbox_opts_valid(visuals: &[Visual], snap: &Snapshot, o: &DrawOpts) -> Option<([f64; 3], [f64; 3])> {
    let mut b = o.bounds;
    if let Some(cad) = o.cad_preview {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in cad.mesh.verts.iter().chain(&cad.mesh.edge_pts).chain(&cad.mesh.vertices) {
            if !p.iter().all(|v| v.is_finite()) {
                continue;
            }
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        if lo[0].is_finite() {
            b = Some(match b {
                Some((a, c)) => ([a[0].min(lo[0]), a[1].min(lo[1]), a[2].min(lo[2])], [c[0].max(hi[0]), c[1].max(hi[1]), c[2].max(hi[2])]),
                None => (lo, hi),
            });
        }
    }
    if let Some(m3d) = o.mag_3d {
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for d in &m3d.domains {
            for p in &d.verts {
                for k in 0..3 {
                    let v = p[k] as f64;
                    if v.is_finite() {
                        lo[k] = lo[k].min(v);
                        hi[k] = hi[k].max(v);
                    }
                }
            }
        }
        if lo[0].is_finite() {
            b = Some(match b {
                Some((a, c)) => ([a[0].min(lo[0]), a[1].min(lo[1]), a[2].min(lo[2])], [c[0].max(hi[0]), c[1].max(hi[1]), c[2].max(hi[2])]),
                None => (lo, hi),
            });
        }
    }
    let vis_b = bbox_iter_opt(visuals.iter(), snap);
    match (vis_b, b) {
        (Some((va, vb)), Some((ea, eb))) => Some((
            [va[0].min(ea[0]), va[1].min(ea[1]), va[2].min(ea[2])],
            [vb[0].max(eb[0]), vb[1].max(eb[1]), vb[2].max(eb[2])],
        )),
        (Some(v), None) => Some(v),
        (None, Some(e)) => Some(e),
        (None, None) => None,
    }
}

fn bbox_opts(visuals: &[Visual], snap: &Snapshot, o: &DrawOpts) -> ([f64; 3], [f64; 3]) {
    bbox_opts_valid(visuals, snap, o).unwrap_or(([-1.0; 3], [1.0; 3]))
}

/// Caller-supplied values for mesh coloring (e.g. harmonic amplitudes / phases); NaN or
/// missing entries keep the mesh color.
#[derive(Default, Clone)]
pub struct NodeValues {
    /// per global FE node
    pub global: Vec<f32>,
    /// per multiphysics part and node
    pub mp: Vec<Vec<f32>>,
    /// per stress part and element (averaged to the nodes); used instead of the node values
    /// on meshes with stress output when non-empty
    pub elem: Vec<Vec<f32>>,
    pub range: (f32, f32),
}

/// World position of an anchor at `snap`.
pub fn anchor_point(a: &Anchor, snap: &Snapshot) -> [f64; 3] {
    anchor_world(a, snap)
}

/// The frame shown last: its inputs (hashed), camera, the overlay drawn by egui and the image.
pub(super) struct Frame {
    key: u64,
    cam: Cam,
    labels: Vec<(Pos2, String, Color32)>,
    anchors: HashMap<u32, Pos2>,
    legend: Option<(&'static str, f32, f32)>,
    overlay: Vec<(Vec<Pos2>, Stroke)>,
    tex: egui::TextureId,
    on_gpu: bool,
    low_res: bool,
}

/// Component and inverse depth per pixel of a software-rendered frame.
pub(super) struct CpuPick {
    w: usize,
    h: usize,
    scale: f32,
    origin: Pos2,
    ids: Vec<u32>,
    inv_z: Vec<f32>,
}

impl CpuPick {
    /// Component and depth of the surface at the screen point `p`.
    fn lookup(&self, p: Pos2) -> Option<(u32, f32)> {
        let (x, y) = (((p.x - self.origin.x) * self.scale).floor(), ((p.y - self.origin.y) * self.scale).floor());
        if x < 0.0 || y < 0.0 || x as usize >= self.w || y as usize >= self.h {
            return None;
        }
        let k = y as usize * self.w + x as usize;
        let (id, iz) = (self.ids[k], self.inv_z[k]);
        (id != BG_ID && iz > 0.0).then(|| (id, 1.0 / iz))
    }
}

/// Fast 64-bit hash of the inputs of a frame (change detection, not security).
struct KeyHasher {
    h: u64,
    /// shared buffers already hashed by content this frame (later uses hash the address only)
    seen: HashSet<usize>,
}

impl KeyHasher {
    fn u64(&mut self, x: u64) {
        self.h = (self.h ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.h ^= self.h >> 29;
    }
    fn f64(&mut self, x: f64) {
        self.u64(x.to_bits());
    }
    fn f32(&mut self, x: f32) {
        self.u64(x.to_bits() as u64);
    }
    fn bytes(&mut self, b: &[u8]) {
        self.u64(b.len() as u64);
        let mut it = b.chunks_exact(8);
        for c in &mut it {
            self.u64(u64::from_le_bytes(c.try_into().unwrap()));
        }
        let rest = it.remainder();
        if !rest.is_empty() {
            let mut w = [0u8; 8];
            w[..rest.len()].copy_from_slice(rest);
            self.u64(u64::from_le_bytes(w));
        }
    }
    /// Plain-data slices only (arrays of numbers / colors: no padding bytes).
    fn pod<T: Copy>(&mut self, s: &[T]) {
        // SAFETY: called with arrays of f32 / f64 / i32 / u32 / u8 and Color32 only, which have no padding
        let b = unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) };
        self.bytes(b);
    }
    fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
    }
    fn shared<T: Copy>(&mut self, ptr: usize, data: &[T]) {
        self.u64(ptr as u64);
        if self.seen.insert(ptr) {
            self.pod(data);
        }
    }
    fn arc<T: Copy>(&mut self, a: &Arc<Vec<T>>) {
        self.shared(Arc::as_ptr(a) as usize, a.as_slice());
    }
    fn anchor(&mut self, a: &Anchor) {
        self.u64(a.body as u64);
        self.pod(&a.local);
    }
    fn color(&mut self, c: Color32) {
        self.u64(u32::from_le_bytes(c.to_array()) as u64);
    }
    fn visual(&mut self, v: &Visual) {
        match v {
            Visual::Body { id, comp, shape, dims, offset, color, name, surf } => {
                self.u64(1);
                self.u64(*id as u64);
                self.u64(*comp as u64);
                self.u64(*shape as u64);
                self.pod(dims);
                self.pod(offset);
                self.pod(color);
                self.str(name);
                if let Some(s) = surf {
                    let p = Arc::as_ptr(s) as usize;
                    self.u64(p as u64);
                    if self.seen.insert(p) {
                        self.pod(&s.verts);
                        self.pod(&s.tris);
                    }
                }
            }
            Visual::Floor { height, size } => {
                self.u64(2);
                self.f64(*height);
                self.f64(*size);
            }
            Visual::Mesh { comp, src, nodes, tris, tri_elem, lines, color, name, stress, scalar, efield } => {
                self.u64(3);
                self.u64(*comp as u64);
                self.u64(match src {
                    NodeSrc::Global => u64::MAX,
                    NodeSrc::Mp(m) => *m as u64,
                });
                self.arc(nodes);
                self.arc(tris);
                self.arc(tri_elem);
                self.arc(lines);
                self.pod(color);
                self.str(name);
                self.u64(stress.map(|s| s as u64).unwrap_or(u64::MAX));
                self.u64(*scalar as u64);
                self.u64(efield.map(|s| s as u64).unwrap_or(u64::MAX));
            }
            Visual::Link { a, b, style, comp } => {
                self.u64(4);
                self.anchor(a);
                self.anchor(b);
                self.u64(*style as u64);
                self.u64(*comp as u64);
            }
            Visual::Joint { at, axis, comp, name } => {
                self.u64(5);
                self.anchor(at);
                self.pod(axis);
                self.u64(*comp as u64);
                self.str(name);
            }
            Visual::Glyph { at, first, glyph, comp, name } => {
                self.u64(9);
                self.anchor(at);
                self.anchor(first);
                self.pod(&glyph.axis);
                self.pod(&glyph.r);
                self.pod(&glyph.teeth);
                self.u64(glyph.kind as u64 | (glyph.internal as u64) << 8 | (glyph.body_frame as u64) << 9);
                self.u64(*comp as u64);
                self.str(name);
            }
            Visual::Marker { at, comp, name, kind } => {
                self.u64(6);
                self.anchor(at);
                self.u64(*comp as u64);
                self.str(name);
                self.u64(*kind as u64);
            }
            Visual::Terrain { comp, dynamic, x0, y0, dx, dy, nx, ny, heights, base, deformable } => {
                self.u64(7);
                self.u64(*comp as u64);
                self.u64(dynamic.map(|d| d as u64).unwrap_or(u64::MAX));
                for x in [*x0, *y0, *dx, *dy, *base] {
                    self.f64(x);
                }
                self.u64(*nx as u64);
                self.u64(*ny as u64);
                self.arc(heights);
                self.u64(*deformable as u64);
            }
            Visual::Particles { comp, cloud, radius, color, name } => {
                self.u64(8);
                self.u64(*comp as u64);
                self.u64(*cloud as u64);
                self.f64(*radius);
                self.pod(color);
                self.str(name);
            }
        }
    }
    fn snapshot(&mut self, s: &Snapshot) {
        self.f64(s.t);
        self.pod(&s.bodies);
        self.pod(&s.nodes);
        self.u64(s.mp.len() as u64);
        for m in &s.mp {
            self.pod(m);
        }
        self.pod(&s.field);
        self.u64(s.stress.len() as u64);
        for m in &s.stress {
            self.pod(m);
        }
        self.u64(s.efield.len() as u64);
        for m in &s.efield {
            self.pod(m);
        }
        self.u64(s.particles.len() as u64);
        for m in &s.particles {
            self.pod(m);
        }
        self.u64(s.soil.len() as u64);
        for tiles in &s.soil {
            self.u64(tiles.len() as u64);
            for t in tiles {
                self.u64(t.i as u64);
                self.u64(t.j as u64);
                self.arc(&t.h);
            }
        }
    }
}

const HL_COL: Color32 = Color32::from_rgb(255, 210, 60);

/// Geometric mean of the positive extents of a 3D box (handles thin/2D/1D shapes gracefully).
fn box_char_size(dx: f64, dy: f64, dz: f64) -> f64 {
    let mut prod = 1.0;
    let mut n = 0;
    for d in [dx.abs(), dy.abs(), dz.abs()] {
        if d > 1e-9 && d.is_finite() {
            prod *= d;
            n += 1;
        }
    }
    match n {
        0 => 0.0,
        1 => prod,
        2 => prod.sqrt(),
        _ => prod.cbrt(),
    }
}

/// Computes a frame-invariant characteristic size [m] for each rigid body visual (and a
/// frame-invariant fallback size from the median body size or the reference-pose extent).
fn compute_body_sizes(visuals: &[Visual], reference: &Snapshot) -> (HashMap<i32, f64>, f64) {
    let mut sizes: HashMap<i32, f64> = HashMap::new();
    for v in visuals {
        let Visual::Body { id, shape, dims, surf, .. } = v else { continue };
        if *id < 0 {
            continue;
        }
        let s = match *shape {
            0 => box_char_size(dims[0], dims[1], dims[2]),
            1 => 2.0 * dims[0].abs(),
            2 => {
                let d = 2.0 * dims[0].abs();
                let l = dims[1].abs();
                if d > 1e-9 && l > 1e-9 { (d * d * l).cbrt() } else { d.max(l) }
            }
            3 => 2.0 * box_char_size(dims[0], dims[1], dims[2]),
            4 => {
                if let Some(surf) = surf
                    && !surf.verts.is_empty()
                {
                    let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                    for p in &surf.verts {
                        for k in 0..3 {
                            let val = p[k] as f64;
                            lo[k] = lo[k].min(val);
                            hi[k] = hi[k].max(val);
                        }
                    }
                    box_char_size(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
                } else {
                    box_char_size(dims[0], dims[1], dims[2])
                }
            }
            _ => 0.0,
        };
        if s > 1e-9 && s.is_finite() {
            sizes.entry(*id).and_modify(|cur| *cur = cur.max(s)).or_insert(s);
        }
    }
    let fallback = if !sizes.is_empty() {
        let mut vals: Vec<f64> = sizes.values().copied().collect();
        vals.sort_by(|a, b| a.total_cmp(b));
        vals[vals.len() / 2]
    } else {
        let (lo, hi) = bbox_iter(visuals.iter(), reference);
        let ref_ext = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]).max(0.05);
        ref_ext * 0.20
    };
    (sizes, fallback.max(1e-4))
}

/// Shared inputs of the scene build (read by the parallel workers).
struct Ctx<'a> {
    view: &'a View3D,
    cam: &'a Cam,
    visuals: &'a [Visual],
    snap: &'a Snapshot,
    reference: &'a Snapshot,
    o: &'a DrawOpts<'a>,
    dark: bool,
    tc: Color32,
    /// frame-invariant characteristic size [m] of each rigid body (for joint glyph & axis scaling)
    body_sizes: HashMap<i32, f64>,
    /// frame-invariant fallback body size [m] when a joint is not attached to any sized body
    fallback_body_size: f64,
    dmax: f32,
    smax: f32,
    /// largest |E| of the electrostatics parts
    emax: f32,
    flo: f32,
    fhi: f32,
    /// some multiphysics node has a temperature
    has_t: bool,
    highlight: HashSet<u32>,
    fixed: HashMap<u32, Color32>,
    /// visuals that may draw their name (bodies sharing a component and name are labelled once)
    label_ok: Vec<bool>,
    /// tiles of deformable soil in this frame: (tile size, tile indices)
    soil: Option<(f64, HashSet<(i32, i32)>)>,
}

/// Number of facets around a shape whose silhouette is `px` points across (a multiple of `mult`).
fn facets(px: f64, mult: usize, lo: usize, hi: usize) -> usize {
    if !px.is_finite() {
        return hi;
    }
    ((px * 0.5).ceil().max(1.0) as usize).next_multiple_of(mult).clamp(lo, hi)
}

impl<'a> Ctx<'a> {
    fn cm(&self, t: f32) -> Color32 {
        self.view.cm(t)
    }
    fn hl(&self, c: u32) -> bool {
        self.highlight.contains(&c)
    }

    /// Characteristic size [m] of the body/bodies attached to a joint (frame-invariant).
    fn attached_body_size(&self, a: &Anchor, b: Option<&Anchor>) -> f64 {
        let lookup = |an: &Anchor| (an.body >= 0).then(|| self.body_sizes.get(&an.body).copied()).flatten().filter(|s| *s > 1e-9);
        let sa = lookup(a);
        let sb = b.and_then(lookup);
        match (sa, sb) {
            (Some(x), Some(y)) => x.min(y),
            (Some(x), None) | (None, Some(x)) => x,
            (None, None) => self.fallback_body_size,
        }
    }

    /// Joint dot with optional axis arrow and name.
    fn joint_dot(&self, sc: &mut Scene, at: &Anchor, first: Option<&Anchor>, axis: &[f64; 3], comp: u32, name: &str) {
        let (cam, snap, reference, view) = (self.cam, self.snap, self.reference, self.view);
        let tc = self.tc;
        let (comp, axis) = (&comp, axis);
        let p = anchor_world(at, snap);
        let hc = self.hl(*comp);
        if let Some(s) = cam.p(p) {
            sc.anchors.push((*comp, s.0));
            let sz = if hc { 13.0 } else { 9.0 };
            sc.overlay.push((vec![s.0, s.0 + Vec2::new(0.1, 0.0)], Stroke::new(sz, Color32::from_rgb(230, 230, 230))));
            sc.overlay.push((vec![s.0, s.0 + Vec2::new(0.1, 0.0)], Stroke::new(sz - 4.0, if hc { HL_COL } else { Color32::from_rgb(220, 60, 60) })));
            if view.show_axes || hc {
                // axis arrow (body rotation applied for body anchors)
                let ax = if at.body >= 0 {
                    snap.bodies
                        .get(at.body as usize)
                        .zip(reference.bodies.get(at.body as usize))
                        .map(|(b, b0)| {
                            let q0 = [b0[3], -b0[4], -b0[5], -b0[6]];
                            qrot([b[3], b[4], b[5], b[6]], qrot(q0, *axis))
                        })
                        .unwrap_or(*axis)
                } else {
                    *axis
                };
                let len = (self.attached_body_size(at, first) * 0.35).max(1e-6);
                sc.line(&[p, add(p, scale(norm(ax), len))], Stroke::new(if hc { 3.0 } else { 2.0 }, if hc { HL_COL } else { Color32::from_rgb(240, 120, 120) }));
            }
            if view.show_names || hc {
                sc.labels.push((s.0, name.to_string(), if hc { HL_COL } else { tc }));
            }
        }
    }

    /// Draws visual `i` into `sc`.
    fn visual(&self, sc: &mut Scene, i: usize) {
        let (cam, snap, reference, o, view) = (self.cam, self.snap, self.reference, self.o, self.view);
        let tc = self.tc;
        match &self.visuals[i] {
            Visual::Body { id, comp, shape, dims, offset, color, name, surf } => {
                let Some(b) = snap.bodies.get(*id as usize) else { return };
                sc.comp = *comp;
                let q = [b[3], b[4], b[5], b[6]];
                let x = [b[0], b[1], b[2]];
                let w = |l: [f64; 3]| add(x, qrot(q, add(l, *offset)));
                let mut col = self.fixed.get(comp).copied().unwrap_or(Color32::from_rgb(color[0], color[1], color[2]));
                if self.hl(*comp) {
                    col = HL_COL;
                }
                let center = w([0.0; 3]);
                if let Some(p) = cam.p(center) {
                    sc.anchors.push((*comp, p.0));
                }
                if view.show_names && !name.is_empty() && self.label_ok[i]
                    && let Some(p) = cam.p(x) {
                        sc.labels.push((p.0, name.clone(), tc));
                    }
                let info = match (*shape, surf) {
                    (0..=3 | 5, _) => None,
                    (_, Some(s)) => Some(view.surf_info(s)),
                    _ => None,
                };
                // bounding sphere: skip bodies outside the view, facet the rest by their size on screen
                let rad = match shape {
                    0 => 0.5 * dot(*dims, *dims).sqrt(),
                    1 | 5 => dims[0],
                    3 => dims[0].max(dims[1]).max(dims[2]),
                    2 => (dims[0] * dims[0] + 0.25 * dims[1] * dims[1]).sqrt(),
                    _ => info.as_ref().map(|i| i.radius).unwrap_or(0.0),
                };
                if !cam.visible(center, rad) {
                    return;
                }
                let zc = cam.depth(center);
                let px = if zc > rad { rad / zc * cam.focal } else { f64::INFINITY };
                if let Some(pt) = o.paint.filter(|pt| pt.bodies.contains(id) && !self.hl(*comp)) {
                    let tris = body_tris(*shape, *dims, surf.as_deref(), info.as_deref(), q, &w, px, pt.step);
                    paint_tris(sc, &tris, pt, col);
                    return;
                }
                match shape {
                    0 => {
                        let h = [dims[0] * 0.5, dims[1] * 0.5, dims[2] * 0.5];
                        let c = |sx: f64, sy: f64, sz: f64| w([sx * h[0], sy * h[1], sz * h[2]]);
                        let faces = [
                            [c(-1., -1., -1.), c(1., -1., -1.), c(1., 1., -1.), c(-1., 1., -1.)],
                            [c(-1., -1., 1.), c(1., -1., 1.), c(1., 1., 1.), c(-1., 1., 1.)],
                            [c(-1., -1., -1.), c(1., -1., -1.), c(1., -1., 1.), c(-1., -1., 1.)],
                            [c(-1., 1., -1.), c(1., 1., -1.), c(1., 1., 1.), c(-1., 1., 1.)],
                            [c(-1., -1., -1.), c(-1., 1., -1.), c(-1., 1., 1.), c(-1., -1., 1.)],
                            [c(1., -1., -1.), c(1., 1., -1.), c(1., 1., 1.), c(1., -1., 1.)],
                        ];
                        for fa in faces {
                            sc.quad(fa[0], fa[1], fa[2], fa[3], col);
                        }
                    }
                    1 | 5 if sc.sphere(center, dims[0].max(1e-9), q, [col, col.gamma_multiply(0.82)]) => {}
                    1 | 3 | 5 => {
                        let s = if *shape == 3 { *dims } else { [dims[0].max(1e-9); 3] };
                        let nu = facets(px, 4, 12, 40);
                        let nv = nu / 2;
                        let loc = |i: usize, j: usize| {
                            let th = std::f64::consts::TAU * i as f64 / nu as f64;
                            let ph = std::f64::consts::PI * j as f64 / nv as f64;
                            [ph.sin() * th.cos(), ph.sin() * th.sin(), ph.cos()]
                        };
                        let pt = |i: usize, j: usize| {
                            let u = loc(i, j);
                            w([s[0] * u[0], s[1] * u[1], s[2] * u[2]])
                        };
                        // ellipsoid normal ∝ (x/a², y/b², z/c²), rotated with the body
                        let nrm = |i: usize, j: usize| {
                            let u = loc(i, j);
                            qrot(q, [u[0] / s[0], u[1] / s[1], u[2] / s[2]])
                        };
                        for i in 0..nu {
                            for j in 0..nv {
                                // soft octant bands show the rotation without faceting
                                let c2 = if (i * 4 / nu + j * 2 / nv) % 2 == 0 { col } else { col.gamma_multiply(0.82) };
                                sc.quad_smooth([pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1)], [nrm(i, j), nrm(i + 1, j), nrm(i + 1, j + 1), nrm(i, j + 1)], c2);
                            }
                        }
                    }
                    2 => {
                        let (rr, h, ax) = (dims[0], dims[1] * 0.5, dims[2] as usize);
                        let map = |v: [f64; 3]| -> [f64; 3] {
                            match ax {
                                0 => [v[2], v[0], v[1]],
                                1 => [v[1], v[2], v[0]],
                                _ => v,
                            }
                        };
                        let ns = facets(px, 8, 16, 48);
                        let pt = |i: usize, z: f64| {
                            let th = std::f64::consts::TAU * i as f64 / ns as f64;
                            w(map([rr * th.cos(), rr * th.sin(), z]))
                        };
                        let nrm = |i: usize| {
                            let th = std::f64::consts::TAU * i as f64 / ns as f64;
                            qrot(q, map([th.cos(), th.sin(), 0.0]))
                        };
                        for i in 0..ns {
                            let c2 = if (i * 8 / ns) % 2 == 0 { col } else { col.gamma_multiply(0.85) };
                            sc.quad_smooth([pt(i, -h), pt(i + 1, -h), pt(i + 1, h), pt(i, h)], [nrm(i), nrm(i + 1), nrm(i + 1), nrm(i)], c2);
                            sc.tri(w(map([0.0, 0.0, h])), pt(i, h), pt(i + 1, h), c2, true);
                            sc.tri(w(map([0.0, 0.0, -h])), pt(i + 1, -h), pt(i, -h), c2, true);
                        }
                    }
                    _ => {
                        if let (Some(s), Some(info)) = (surf, info) {
                            let pos: Vec<[f64; 3]> = s.verts.iter().map(|p| w([p[0] as f64, p[1] as f64, p[2] as f64])).collect();
                            // normals of the local frame, turned with the body
                            par_build(sc, s.tris.len().min(info.normals.len()), 4096, |sc, k| {
                                let t = s.tris[k];
                                sc.tri_smooth(t.map(|k| pos[k as usize]), info.normals[k].map(|n| qrot(q, n)), [col; 3]);
                            });
                        }
                    }
                }
            }
            Visual::Floor { .. } | Visual::Terrain { .. } if !view.show_ground => {}
            Visual::Terrain { comp, dynamic: Some(k), x0, y0, dx, nx, ny, base, .. } => {
                // deformable soil: the stored tiles, cells inside the patch; runs of undisturbed cells
                // of a row are drawn as one quad
                sc.comp = *comp;
                let Some(tiles) = snap.soil.get(*k) else { return };
                let n = omp::run::TERRAIN_TILE;
                let ts = dx * n as f64;
                let (xe, ye) = (x0 + dx * (*nx as f64 - 1.0), y0 + dx * (*ny as f64 - 1.0));
                let col = |h: f64| -> Color32 {
                    // sand, darker where the soil sank
                    let s = ((*base - h) / 0.12).clamp(0.0, 1.0) as f32;
                    Color32::from_rgb((196.0 - 90.0 * s) as u8, (172.0 - 90.0 * s) as u8, (124.0 - 70.0 * s) as u8)
                };
                let flat_col = col(*base);
                par_build(sc, tiles.len(), 4, |sc, ti| {
                    let t = &tiles[ti];
                    if t.h.len() < (n + 1) * (n + 1) {
                        return;
                    }
                    let (ox, oy) = (t.i as f64 * ts, t.j as f64 * ts);
                    let z = |i: usize, j: usize| t.h[j * (n + 1) + i] as f64;
                    let p = |i: usize, j: usize| [ox + i as f64 * dx, oy + j as f64 * dx, z(i, j)];
                    let inside = |i: usize, j: usize| {
                        let (cx, cy) = (ox + (i as f64 + 0.5) * dx, oy + (j as f64 + 0.5) * dx);
                        cx > *x0 && cx < xe && cy > *y0 && cy < ye
                    };
                    let flat = |i: usize, j: usize| [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)].iter().all(|&(a, b)| (z(a, b) - base).abs() < 5e-4);
                    for j in 0..n {
                        let mut i = 0;
                        while i < n {
                            if !inside(i, j) {
                                i += 1;
                                continue;
                            }
                            if flat(i, j) {
                                let s0 = i;
                                while i < n && inside(i, j) && flat(i, j) {
                                    i += 1;
                                }
                                let (xa, xb, ya, yb) = (ox + s0 as f64 * dx, ox + i as f64 * dx, oy + j as f64 * dx, oy + (j + 1) as f64 * dx);
                                sc.quad([xa, ya, *base], [xb, ya, *base], [xb, yb, *base], [xa, yb, *base], flat_col);
                                continue;
                            }
                            let (a, b, c, d) = (p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1));
                            let cc = col((a[2] + b[2] + c[2] + d[2]) * 0.25);
                            sc.tri(a, b, c, cc, true);
                            sc.tri(a, c, d, cc, true);
                            i += 1;
                        }
                    }
                });
            }
            Visual::Terrain { comp, x0, y0, dx, dy, nx, ny, heights, .. } => {
                sc.comp = *comp;
                let hs = heights.as_slice();
                if hs.len() < nx * ny || *nx < 2 || *ny < 2 {
                    return;
                }
                let rigid = if self.dark { Color32::from_rgb(70, 76, 70) } else { Color32::from_rgb(178, 184, 172) };
                // tiles of deformable soil of this frame: a flat patch leaves them out (the soil there
                // may sink below the patch); the rows of tiles are covered with runs of quads between them
                if let Some((ts, holes)) = self.soil.as_ref().filter(|s| !s.1.is_empty() && *nx == 2 && *ny == 2) {
                    let ts = *ts;
                    let h = hs[0] as f64 - 0.002;
                    let (xa, xb, ya, yb) = (*x0, x0 + dx, *y0, y0 + dy);
                    let (ia, ib) = ((xa / ts).floor() as i32, (xb / ts).ceil() as i32 - 1);
                    for j in (ya / ts).floor() as i32..=(yb / ts).ceil() as i32 - 1 {
                        let (y_lo, y_hi) = ((j as f64 * ts).max(ya), ((j + 1) as f64 * ts).min(yb));
                        let mut i = ia;
                        while i <= ib {
                            if holes.contains(&(i, j)) {
                                i += 1;
                                continue;
                            }
                            let s0 = i;
                            while i <= ib && !holes.contains(&(i, j)) {
                                i += 1;
                            }
                            let (x_lo, x_hi) = ((s0 as f64 * ts).max(xa), (i as f64 * ts).min(xb));
                            sc.quad([x_lo, y_lo, h], [x_hi, y_lo, h], [x_hi, y_hi, h], [x_lo, y_hi, h], rigid);
                        }
                    }
                    return;
                }
                let (nx, ny) = (*nx, *ny);
                let pt = |i: usize, j: usize| [x0 + i as f64 * dx, y0 + j as f64 * dy, hs[j * nx + i] as f64];
                par_build(sc, ny - 1, 16, |sc, j| {
                    for i in 0..nx - 1 {
                        let (a, b, c, d) = (pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1));
                        sc.tri(a, b, c, rigid, true);
                        sc.tri(a, c, d, rigid, true);
                    }
                });
            }
            Visual::Floor { height, size } => {
                let s = *size;
                sc.comp = u32::MAX;
                let c = if self.dark { Color32::from_rgb(60, 64, 72) } else { Color32::from_rgb(190, 194, 200) };
                sc.quad([-s, -s, *height], [s, -s, *height], [s, s, *height], [-s, s, *height], c);
            }
            Visual::Mesh { comp, src, nodes, tris, tri_elem, lines, color, name, stress, scalar, efield } => {
                sc.comp = *comp;
                let field = view.field;
                let (dmax, smax, emax, flo, fhi) = (self.dmax, self.smax, self.emax, self.flo, self.fhi);
                let fc = self.fixed.get(comp).copied();
                let base = if self.hl(*comp) { HL_COL } else { fc.unwrap_or(Color32::from_rgb(color[0], color[1], color[2])) };
                if !nodes.is_empty()
                    && let Some(p) = cam.p(mesh_node(snap, *src, nodes, (nodes.len() / 2) as u32)) {
                        sc.anchors.push((*comp, p.0));
                    }
                let id_of = |k: u32| nodes.get(k as usize).copied().unwrap_or(0).max(0) as usize;
                let disp = |k: u32| -> f32 {
                    let a = mesh_node(snap, *src, nodes, k);
                    let b0 = mesh_node(reference, *src, nodes, k);
                    (((a[0] - b0[0]).powi(2) + (a[1] - b0[1]).powi(2) + (a[2] - b0[2]).powi(2)).sqrt()) as f32
                };
                let temp = |k: u32| -> Option<f32> {
                    match src {
                        NodeSrc::Mp(m) => snap.mp.get(*m).and_then(|v| v.get(id_of(k))).map(|p| p[3]),
                        NodeSrc::Global if *scalar => snap.field.get(id_of(k)).copied(),
                        _ => None,
                    }
                };
                let has_t = matches!(src, NodeSrc::Mp(_)) && self.has_t;
                let ext_val = |k: u32| -> Option<f32> {
                    let nv = o.values?;
                    let v = match src {
                        NodeSrc::Global => nv.global.get(id_of(k)).copied(),
                        NodeSrc::Mp(m) => nv.mp.get(*m).and_then(|x| x.get(id_of(k))).copied(),
                    }?;
                    v.is_finite().then_some(v)
                };
                let ext_t = |v: f32| -> f32 {
                    let (lo, hi) = o.values.map(|n| n.range).unwrap_or((0.0, 1.0));
                    (v - lo) / (hi - lo).max(1e-30)
                };
                let vcol = |k: u32| -> Color32 {
                    if fc.is_some() {
                        return base;
                    }
                    if o.values.is_some() {
                        return ext_val(k).map(|v| self.cm(ext_t(v))).unwrap_or(base);
                    }
                    match field {
                        Field::Displacement => self.cm(disp(k) / dmax),
                        Field::Temperature if has_t => self.cm((temp(k).unwrap_or(o.t_range.0) - o.t_range.0) / (o.t_range.1 - o.t_range.0).max(1e-9)),
                        Field::Scalar if *scalar && fhi > flo => self.cm((temp(k).unwrap_or(flo) - flo) / (fhi - flo)),
                        _ => base,
                    }
                };
                let node = |k: usize| mesh_node(snap, *src, nodes, k as u32);
                let pos: Vec<[f64; 3]> = if nodes.len() > 20_000 { (0..nodes.len()).into_par_iter().map(node).collect() } else { (0..nodes.len()).map(node).collect() };
                let cn = corner_normals_with(&pos, tris, &view.adjacency(tris, pos.len()));
                // element stresses averaged to the nodes for smooth contours
                let ext_elem = o.values.and_then(|nv| stress.and_then(|si| nv.elem.get(si)));
                let avg = |es: &[f32]| -> Vec<f32> {
                    let mut acc = vec![(0.0f32, 0u32); nodes.len()];
                    for (ti, t) in tris.iter().enumerate() {
                        let e = tri_elem.get(ti).copied().unwrap_or(0) as usize;
                        let v = es.get(e).copied().unwrap_or(0.0);
                        for k in t {
                            if let Some(a) = acc.get_mut(*k as usize) {
                                a.0 += v;
                                a.1 += 1;
                            }
                        }
                    }
                    acc.iter().map(|(s, n)| if *n > 0 { s / *n as f32 } else { 0.0 }).collect()
                };
                // |E| of an electrostatics part (per element), scaled by the largest |E| of the model
                let efield_vals = if field == Field::EField && fc.is_none() && o.values.is_none() { efield.and_then(|ei| snap.efield.get(ei)) } else { None };
                let node_scale = if efield_vals.is_some() { emax } else { smax };
                let node_stress: Option<Vec<f32>> = match (field, stress) {
                    _ if o.values.is_some() && ext_elem.is_none() => None,
                    _ if efield_vals.is_some() => efield_vals.map(|es| avg(es)),
                    (_, Some(si)) if fc.is_none() && (field == Field::Stress || ext_elem.is_some()) => ext_elem.or(snap.stress.get(*si)).map(|es| avg(es)),
                    _ => None,
                };
                par_build(sc, tris.len(), 4096, |sc, ti| {
                    let t = tris[ti];
                    let vw = t.map(|k| pos[k as usize]);
                    let cols = match &node_stress {
                        Some(ns) if ext_elem.is_some() => t.map(|k| ns.get(k as usize).copied().filter(|v| v.is_finite()).map(|v| self.cm(ext_t(v))).unwrap_or(base)),
                        Some(ns) => t.map(|k| self.cm(ns.get(k as usize).copied().unwrap_or(0.0) / node_scale)),
                        None => t.map(vcol),
                    };
                    sc.tri_smooth(vw, cn[ti], cols);
                });
                let lw = if tris.is_empty() { 4.0 } else { 1.0 };
                par_build(sc, lines.len(), 8192, |sc, li| {
                    let l = lines[li];
                    let (a, bb) = (pos.get(l[0] as usize).copied().unwrap_or([0.0; 3]), pos.get(l[1] as usize).copied().unwrap_or([0.0; 3]));
                    let c = if !tris.is_empty() {
                        Color32::from_black_alpha(90)
                    } else if o.values.is_some() {
                        vcol(l[0])
                    } else if field == Field::Displacement {
                        self.cm(disp(l[0]).max(disp(l[1])) / dmax)
                    } else {
                        base
                    };
                    sc.line(&[a, bb], Stroke::new(lw, c));
                });
                if view.show_names && !nodes.is_empty()
                    && let Some(p) = cam.p(mesh_node(snap, *src, nodes, (nodes.len() / 2) as u32)) {
                        sc.labels.push((p.0, name.clone(), tc));
                    }
            }
            Visual::Link { a, b, style, comp } => {
                let pa = anchor_world(a, snap);
                let pb = anchor_world(b, snap);
                if let Some(s) = cam.p(add(pa, scale(sub(pb, pa), 0.5))) {
                    sc.anchors.push((*comp, s.0));
                }
                let hc = self.hl(*comp);
                match style {
                    LinkStyle::Rod => sc.line(&[pa, pb], Stroke::new(3.0, if hc { HL_COL } else { Color32::from_rgb(200, 200, 200) })),
                    LinkStyle::Actuator => {
                        let m = add(pa, scale(sub(pb, pa), 0.55));
                        sc.line(&[pa, m], Stroke::new(8.0, if hc { HL_COL } else { Color32::from_rgb(90, 110, 160) }));
                        sc.line(&[pa, pb], Stroke::new(3.0, Color32::from_rgb(210, 210, 215)));
                    }
                    LinkStyle::Spring => {
                        let d = sub(pb, pa);
                        let l = dot(d, d).sqrt().max(1e-9);
                        let e = norm(d);
                        let h = if e[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
                        let p1 = norm(cross(e, h));
                        let amp = (l * 0.08).clamp(0.01, 0.05);
                        let nz = 14;
                        let mut pts = vec![pa];
                        for i in 1..nz {
                            let s = i as f64 / nz as f64;
                            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
                            pts.push(add(add(pa, scale(d, s)), scale(p1, amp * side)));
                        }
                        pts.push(pb);
                        sc.line(&pts, Stroke::new(2.0, if hc { HL_COL } else { Color32::from_rgb(240, 190, 80) }));
                    }
                }
            }
            Visual::Joint { at, axis, comp, name } => self.joint_dot(sc, at, None, axis, *comp, name),
            Visual::Glyph { at, first, glyph, comp, name } if !view.show_glyphs => self.joint_dot(sc, at, Some(first), &glyph.axis, *comp, name),
            Visual::Glyph { at, first, glyph, comp, name } => {
                use omp::mechviz::glyph::{polys, twist_about, Side, Tone};
                let hc = self.hl(*comp);
                let (pa, pb) = (anchor_world(first, snap), anchor_world(at, snap));
                if let Some(s) = cam.p(pb) {
                    sc.anchors.push((*comp, s.0));
                    if view.show_names || hc {
                        sc.labels.push((s.0, name.clone(), if hc { HL_COL } else { tc }));
                    }
                }
                // rotation of a body since the reference pose
                let rel = |a: &Anchor| -> [f64; 4] {
                    match (snap.bodies.get(a.body.max(0) as usize), reference.bodies.get(a.body.max(0) as usize)) {
                        (Some(b), Some(b0)) if a.body >= 0 => omp::assemble::qmul([b[3], b[4], b[5], b[6]], [b0[3], -b0[4], -b0[5], -b0[6]]),
                        _ => [1.0, 0.0, 0.0, 0.0],
                    }
                };
                // joints: axis given at the reference pose, follows the guide body; gears: axis in the frame of the first body
                let axis = if glyph.body_frame {
                    match snap.bodies.get(first.body.max(0) as usize) {
                        Some(b) if first.body >= 0 => qrot([b[3], b[4], b[5], b[6]], glyph.axis),
                        _ => glyph.axis,
                    }
                } else {
                    qrot(rel(at), glyph.axis)
                };
                let side = |p: [f64; 3], a: &Anchor| Side { pos: p, phase: twist_about(rel(a), axis) };
                let glyph_size = (self.attached_body_size(first, Some(at)) * 0.20).max(1e-6);
                for poly in polys(glyph, axis, glyph_size, side(pa, first), side(pb, at)) {
                    let (w, col) = match poly.tone {
                        Tone::Housing => (1.5, Color32::from_rgb(150, 160, 180)),
                        Tone::Moving => (2.0, Color32::from_rgb(95, 160, 215)),
                        Tone::Pin => (1.2, Color32::from_rgb(200, 200, 205)),
                        Tone::Belt => (3.0, Color32::from_rgb(200, 150, 70)),
                        Tone::Tick => (1.5, Color32::from_rgb(230, 190, 110)),
                    };
                    sc.line(&poly.pts, Stroke::new(w, if hc { HL_COL } else { col }));
                }
            }
            Visual::Particles { comp, cloud, radius, color, name } => {
                sc.comp = *comp;
                let col = if self.hl(*comp) { HL_COL } else { Color32::from_rgb(color[0], color[1], color[2]) };
                let pts = snap.particles.get(*cloud).map(|v| v.as_slice()).unwrap_or(&[]);
                let r = radius.max(1e-9);
                // each particle as an analytic sphere; near the camera as a small octahedron (clipped)
                par_build(sc, pts.len(), 2048, |sc, k| {
                    let q = pts[k];
                    let c = [q[0] as f64, q[1] as f64, q[2] as f64];
                    if sc.sphere(c, r, [1.0, 0.0, 0.0, 0.0], [col; 2]) {
                        return;
                    }
                    let px = [c[0] + r, c[1], c[2]];
                    let nx = [c[0] - r, c[1], c[2]];
                    let py = [c[0], c[1] + r, c[2]];
                    let ny = [c[0], c[1] - r, c[2]];
                    let pz = [c[0], c[1], c[2] + r];
                    let nz = [c[0], c[1], c[2] - r];
                    for (a, b) in [(px, py), (py, nx), (nx, ny), (ny, px)] {
                        sc.tri(a, b, pz, col, true);
                        sc.tri(b, a, nz, col, true);
                    }
                });
                if view.show_names
                    && let Some(q) = pts.first()
                    && let Some(p) = cam.p([q[0] as f64, q[1] as f64, q[2] as f64]) {
                        sc.labels.push((p.0, name.clone(), tc));
                    }
            }
            Visual::Marker { at, comp, name, kind } => {
                let p = anchor_world(at, snap);
                let hc = self.hl(*comp);
                if let Some(s) = cam.p(p) {
                    sc.anchors.push((*comp, s.0));
                    sc.labels.push((s.0, kind.to_string(), if hc { HL_COL } else { Color32::from_rgb(120, 200, 255) }));
                    if hc || view.show_names {
                        sc.labels.push((s.0, name.clone(), if hc { HL_COL } else { tc }));
                    }
                }
            }
        }
    }
}

impl View3D {
    /// Camera mode menu: fixed, following the whole model, or following one part.
    pub fn follow_menu(&mut self, ui: &mut egui::Ui, salt: &str, visuals: &[Visual]) {
        let mut parts: Vec<(u32, String)> = vec![];
        let mut seen: HashSet<u32> = HashSet::new();
        for v in visuals {
            let (comp, name) = match v {
                Visual::Body { comp, name, .. } | Visual::Mesh { comp, name, .. } | Visual::Particles { comp, name, .. } => (*comp, name),
                _ => continue,
            };
            if !name.is_empty() && seen.insert(comp) {
                parts.push((comp, name.clone()));
            }
        }
        let cur = match (self.follow, self.track) {
            (false, _) => "fixed".to_string(),
            (true, None) => "whole model".to_string(),
            (true, Some(c)) => parts.iter().find(|p| p.0 == c).map(|p| p.1.clone()).unwrap_or_else(|| "whole model".into()),
        };
        egui::ComboBox::from_id_salt(salt).selected_text(format!("camera: {cur}")).width(170.0).show_ui(ui, |ui| {
            if ui.selectable_label(!self.follow, "fixed").on_hover_text("The camera stays where it is").clicked() {
                self.follow = false;
            }
            if ui.selectable_label(self.follow && self.track.is_none(), "follow whole model").on_hover_text("Keep the camera centered on the model").clicked() {
                (self.follow, self.track) = (true, None);
            }
            ui.separator();
            for (c, n) in &parts {
                if ui.selectable_label(self.follow && self.track == Some(*c), format!("follow {n}")).clicked() {
                    (self.follow, self.track) = (true, Some(*c));
                }
            }
        });
    }

    /// Fits the camera to a bounding box.
    pub fn fit_box(&mut self, lo: [f64; 3], hi: [f64; 3]) {
        self.target = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
        self.dist = dot(sub(hi, lo), sub(hi, lo)).sqrt().max(1e-4) * 1.6;
        self.fitted = true;
        self.user_panned = false;
    }

    pub fn fit(&mut self, visuals: &[Visual], snap: &Snapshot) {
        let (lo, hi) = bbox(visuals, snap);
        self.fit_box(lo, hi);
    }

    /// Normals and radius of a rigid surface, computed once (local frame).
    fn surf_info(&self, s: &Arc<TriSurf>) -> Arc<SurfInfo> {
        let key = Arc::as_ptr(s) as usize;
        // the cache holds a weak reference: the address cannot be reused while the entry exists
        if let Some((_, info)) = self.surf_cache.lock().unwrap().get(&key).filter(|(w, _)| w.strong_count() > 0) {
            return info.clone();
        }
        let p: Vec<[f64; 3]> = s.verts.iter().map(|v| [v[0] as f64, v[1] as f64, v[2] as f64]).collect();
        let radius = p.iter().map(|v| dot(*v, *v)).fold(0.0, f64::max).sqrt();
        let info = Arc::new(SurfInfo { normals: corner_normals(&p, &s.tris), radius });
        let mut m = self.surf_cache.lock().unwrap();
        if m.len() > 256 {
            m.retain(|_, (w, _)| w.strong_count() > 0);
        }
        m.insert(key, (Arc::downgrade(s), info.clone()));
        info
    }

    /// Node → triangle adjacency of a mesh, computed once per triangle list.
    fn adjacency(&self, tris: &Arc<Vec<[u32; 3]>>, n: usize) -> Arc<Adjacency> {
        let key = Arc::as_ptr(tris) as usize;
        if let Some((_, _, a)) = self.adj_cache.lock().unwrap().get(&key).filter(|(w, nn, _)| *nn == n && w.strong_count() > 0) {
            return a.clone();
        }
        let a = Arc::new(adjacency(n, tris));
        let mut m = self.adj_cache.lock().unwrap();
        if m.len() > 256 {
            m.retain(|_, (w, _, _)| w.strong_count() > 0);
        }
        m.insert(key, (Arc::downgrade(tris), n, a.clone()));
        a
    }

    /// Builds the projected scene (triangles, spheres, line segments, labels) and the field legend.
    fn build_scene<'c>(&self, cam: &'c Cam, visuals: &[Visual], snap: &Snapshot, reference: &Snapshot, o: &DrawOpts, dark: bool) -> (Scene<'c>, Option<(&'static str, f32, f32)>) {
        let (r, u, f) = (cam.r, cam.u, cam.f);
        let light = norm(add(scale(f, -1.0), add(scale(u, 0.6), scale(r, -0.4))));
        let mut sc = Scene::new(cam, light);
        let tc = if dark { Color32::WHITE } else { Color32::BLACK };

        // ground grid
        let (lo, hi) = bbox_opts(visuals, reference, o);
        let ext = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]).max(0.05);
        let step = 10f64.powf((ext / 4.0).log10().floor());
        let zg = lo[2].min(0.0);
        let n = ((ext * 1.5) / step).ceil().min(60.0) as i32;
        let gc = if dark { Color32::from_rgba_unmultiplied(255, 255, 255, 16) } else { Color32::from_rgba_unmultiplied(0, 0, 0, 22) };
        let cx = (self.target[0] / step).round() * step;
        let cy = (self.target[1] / step).round() * step;
        for i in -n..=n {
            let x = cx + i as f64 * step;
            let y = cy + i as f64 * step;
            sc.line(&[[x, cy - n as f64 * step, zg], [x, cy + n as f64 * step, zg]], Stroke::new(1.0, gc));
            sc.line(&[[cx - n as f64 * step, y, zg], [cx + n as f64 * step, y, zg]], Stroke::new(1.0, gc));
        }
        let al = step;
        sc.line(&[[0.0; 3], [al, 0.0, 0.0]], Stroke::new(2.0, Color32::from_rgb(220, 70, 70)));
        sc.line(&[[0.0; 3], [0.0, al, 0.0]], Stroke::new(2.0, Color32::from_rgb(70, 190, 70)));
        sc.line(&[[0.0; 3], [0.0, 0.0, al]], Stroke::new(2.0, Color32::from_rgb(80, 120, 230)));

        // field ranges
        let mut dmax: f32 = 1e-12;
        for (a, b) in snap.nodes.iter().zip(reference.nodes.iter()) {
            dmax = dmax.max(((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt());
        }
        for (ma, mb) in snap.mp.iter().zip(reference.mp.iter()) {
            for (a, b) in ma.iter().zip(mb.iter()) {
                dmax = dmax.max(((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt());
            }
        }
        let smax = snap.stress.iter().flatten().cloned().fold(1e-12f32, f32::max);
        let emax = snap.efield.iter().flatten().cloned().filter(|v| v.is_finite()).fold(1e-30f32, f32::max);
        let (flo, fhi) = snap.field.iter().cloned().fold((f32::INFINITY, f32::NEG_INFINITY), |a, v| (a.0.min(v), a.1.max(v)));
        let has_t = snap.mp.iter().flatten().any(|p| p[3] != 0.0);
        let field = self.field;

        // the legend of the field coloring (the last mesh that sets one wins, displacement only if none)
        let mut legend: Option<(&'static str, f32, f32)> = None;
        if o.values.is_none() {
            for v in visuals {
                if let Visual::Mesh { src, stress, scalar, efield, .. } = v {
                    let has_t = matches!(src, NodeSrc::Mp(_)) && has_t;
                    match field {
                        Field::Displacement => {
                            legend.get_or_insert(("|u| [m]", 0.0, dmax));
                        }
                        Field::Stress if stress.is_some() => legend = Some(("σ_vM [Pa]", 0.0, smax)),
                        Field::Temperature if has_t => legend = Some(("T [K]", o.t_range.0, o.t_range.1)),
                        Field::EField if efield.is_some() => legend = Some(("|E| [V/m]", 0.0, emax)),
                        Field::Scalar if *scalar && fhi > flo => legend = Some(("\u{1}field", flo, fhi)),
                        _ => {}
                    }
                }
            }
        }
        // bodies sharing a component and a name (granular beds) are labelled once
        let label_ok: Vec<bool> = if self.show_names {
            let mut named: HashSet<(u32, &str)> = HashSet::new();
            visuals
                .iter()
                .map(|v| match v {
                    Visual::Body { comp, name, .. } => named.insert((*comp, name.as_str())),
                    _ => true,
                })
                .collect()
        } else {
            vec![false; visuals.len()]
        };
        let soil = visuals.iter().find_map(|v| match v {
            Visual::Terrain { dynamic: Some(k), dx, .. } => snap.soil.get(*k).map(|t| (dx * omp::run::TERRAIN_TILE as f64, t.iter().map(|t| (t.i, t.j)).collect())),
            _ => None,
        });
        let (body_sizes, fallback_body_size) = compute_body_sizes(visuals, reference);
        let ctx = Ctx {
            view: self,
            cam,
            visuals,
            snap,
            reference,
            o,
            dark,
            tc,
            body_sizes,
            fallback_body_size,
            dmax,
            smax,
            emax,
            flo,
            fhi,
            has_t,
            highlight: o.highlight.iter().copied().collect(),
            fixed: o.comp_colors.iter().copied().collect(),
            label_ok,
            soil,
        };
        par_build(&mut sc, visuals.len(), 8, |sc, i| ctx.visual(sc, i));

        sc.comp = u32::MAX;
        sc.blend = true;
        for (verts, tris, cols, shade) in &o.surfaces {
            par_build(&mut sc, tris.len(), 8192, |sc, ti| {
                let t = tris[ti];
                let c = t.map(|k| cols.get(k as usize).copied().unwrap_or(Color32::TRANSPARENT));
                if c.iter().any(|x| x.a() == 0) {
                    return;
                }
                let v = t.map(|k| verts[k as usize]);
                if *shade {
                    let n = cross(sub(v[1], v[0]), sub(v[2], v[0]));
                    sc.tri_smooth(v, [n; 3], c);
                } else if let (Some(pa), Some(pb), Some(pc)) = (cam.p(v[0]), cam.p(v[1]), cam.p(v[2])) {
                    sc.push_tri([pa, pb, pc], c);
                }
            });
        }
        sc.blend = false;
        for (verts, tris, cols, nrm) in &o.meshes {
            par_build(&mut sc, tris.len(), 8192, |sc, ti| {
                let t = tris[ti];
                let c = t.map(|k| cols.get(k as usize).copied().unwrap_or(Color32::TRANSPARENT));
                if c.iter().any(|x| x.a() == 0) {
                    return;
                }
                let v = t.map(|k| verts[k as usize]);
                let n = if nrm.len() == verts.len() { t.map(|k| nrm[k as usize]) } else { [cross(sub(v[1], v[0]), sub(v[2], v[0])); 3] };
                sc.tri_smooth(v, n, c);
            });
        }
        for (a, b, c) in &o.lines3d {
            sc.line(&[*a, *b], Stroke::new(1.5, *c));
        }
        for (pts, c, w) in &o.polylines {
            sc.line(pts, Stroke::new(*w, *c));
        }
        par_build(&mut sc, o.dots.len(), 8192, |sc, k| {
            let (p, c, d) = &o.dots[k];
            sc.line(&[*p, *p], Stroke::new(*d, *c));
        });
        if let Some(cad) = o.cad_preview {
            let m = cad.mesh;
            let pick_faces = matches!(cad.pick_mode, None | Some(PickEntityKind::Face));
            let pick_edges = matches!(cad.pick_mode, Some(PickEntityKind::Edge));
            let hl_faces: HashSet<u32> = cad.highlight_faces.iter().copied().collect();
            let hl_edges: HashSet<u32> = cad.highlight_edges.iter().copied().collect();
            let hl_verts: HashSet<u32> = cad.highlight_vertices.iter().copied().collect();
            let face_cols: HashMap<u32, Color32> = cad.face_colors.iter().copied().collect();
            if !m.tris.is_empty() && !m.verts.is_empty() {
                let adj = adjacency(m.verts.len(), &m.tris);
                let fnorm: Vec<[f64; 3]> = m.tris.iter().map(|t| cross(sub(m.verts[t[1] as usize], m.verts[t[0] as usize]), sub(m.verts[t[2] as usize], m.verts[t[0] as usize]))).collect();
                let funit: Vec<[f64; 3]> = fnorm.iter().map(|n| norm(*n)).collect();
                for (ti, t) in m.tris.iter().enumerate() {
                    let fid = m.face_ids.get(ti).copied().unwrap_or(0);
                    sc.comp = if pick_faces { PickSubId::new(PickEntityKind::Face, fid).pack() } else { u32::MAX };
                    let col = if hl_faces.contains(&fid) {
                        HL_COL
                    } else {
                        face_cols.get(&fid).copied().unwrap_or(cad.base_color)
                    };
                    let ni = funit[ti];
                    let cn = t.map(|k| {
                        let mut acc = [0.0; 3];
                        if let (Some(a), Some(b)) = (adj.start.get(k as usize), adj.start.get(k as usize + 1)) {
                            for &j in &adj.list[*a as usize..*b as usize] {
                                let jfid = m.face_ids.get(j as usize).copied().unwrap_or(0);
                                if jfid == fid && dot(ni, funit[j as usize]) > 0.76 {
                                    acc = add(acc, fnorm[j as usize]);
                                }
                            }
                        }
                        if dot(acc, acc) > 0.0 { norm(acc) } else { ni }
                    });
                    sc.tri_smooth(t.map(|k| m.verts[k as usize]), cn, [col; 3]);
                }
            }
            sc.comp = u32::MAX;
            if cad.show_edges && !m.edge_segs.is_empty() {
                let edge_col = if dark { Color32::from_rgb(220, 226, 236) } else { Color32::from_rgb(35, 40, 50) };
                let base_w = if m.tris.is_empty() { 2.6 } else { 1.6 };
                for (si, seg) in m.edge_segs.iter().enumerate() {
                    let (Some(&a), Some(&b)) = (m.edge_pts.get(seg[0] as usize), m.edge_pts.get(seg[1] as usize)) else { continue };
                    let eid = m.edge_ids.get(si).copied().unwrap_or(0);
                    let hl = hl_edges.contains(&eid);
                    let c = if hl { HL_COL } else if m.tris.is_empty() { cad.base_color } else { edge_col };
                    let w = if hl { base_w + 1.4 } else { base_w };
                    let pid = if pick_edges { PickSubId::new(PickEntityKind::Edge, eid).pack() } else { u32::MAX };
                    sc.line_id(&[a, b], Stroke::new(w, c), pid);
                }
            }
            if cad.show_vertices {
                let vcol = if dark { Color32::from_rgb(160, 200, 255) } else { Color32::from_rgb(45, 95, 190) };
                for (vi, &p) in m.vertices.iter().enumerate() {
                    let hl = hl_verts.contains(&(vi as u32));
                    let c = if hl { HL_COL } else { vcol };
                    let w = if hl { 8.0 } else { 5.0 };
                    sc.line(&[p, p], Stroke::new(w, c));
                }
            }
        }
        if let Some(m3d) = o.mag_3d && !m3d.domains.is_empty() {
            let show_mag_surf = self.mag3d.show_surface && (self.field == Field::MagB || visuals.is_empty());
            if show_mag_surf
                || self.mag3d.show_slice
                || self.mag3d.show_vectors
                || self.mag3d.show_streamlines
                || self.mag3d.show_isosurface
            {
                if let Some(ml) = self.append_mag3d(&mut sc, m3d, o.mag_3d_frame, o.mag_3d_phase, show_mag_surf, dark)
                    && legend.is_none()
                {
                    legend = Some(ml);
                }
            }
        }
        (sc, legend)
    }

    fn cm(&self, t: f32) -> Color32 {
        match self.cmap {
            Some(c) => {
                let x = c.eval(t as f64);
                Color32::from_rgb(x[0], x[1], x[2])
            }
            None => colormap(t),
        }
    }

    fn append_mag3d<'c>(
        &self,
        sc: &mut Scene<'c>,
        m3d: &omp::mag::viz::Mag3dViz,
        frame_idx: usize,
        phase_rad: Option<f32>,
        show_surf: bool,
        _dark: bool,
    ) -> Option<(&'static str, f32, f32)> {
        let field = self.mag3d.field;
        fn qfield_of(fr: &omp::mag::viz::Mag3dFrame, field: Mag3dField) -> &omp::cfd::viz::QField {
            match field {
                Mag3dField::BMag => &fr.b_mag,
                Mag3dField::Bx => &fr.bx,
                Mag3dField::By => &fr.by,
                Mag3dField::Bz => &fr.bz,
                Mag3dField::HMag => &fr.h_mag,
                Mag3dField::Hx => &fr.hx,
                Mag3dField::Hy => &fr.hy,
                Mag3dField::Hz => &fr.hz,
                Mag3dField::JMag => &fr.j_mag,
                Mag3dField::LossDensity => &fr.loss_density,
                Mag3dField::EnergyDensity => &fr.energy_density,
                Mag3dField::Phi => &fr.phi,
            }
        }
        let harm_sc = if self.mag3d.animate_harmonic {
            phase_rad.map(|th| th.sin_cos())
        } else {
            None
        };
        let decode_harm_comp = |re_q: &omp::cfd::viz::QField, im_q: &omp::cfd::viz::QField| -> Vec<f32> {
            let re = re_q.decode();
            if let Some((sin_t, cos_t)) = harm_sc
                && !im_q.is_empty()
            {
                let im = im_q.decode();
                re.iter()
                    .enumerate()
                    .map(|(i, &r)| r * cos_t - im.get(i).copied().unwrap_or(0.0) * sin_t)
                    .collect()
            } else {
                re
            }
        };

        let mut f_lo = f32::INFINITY;
        let mut f_hi = f32::NEG_INFINITY;
        let mut bmax = 0.0f32;
        for (di, d) in m3d.domains.iter().enumerate() {
            if let Some(ad) = self.mag3d.active_domain
                && ad < m3d.domains.len()
                && di != ad
            {
                continue;
            }
            if self.mag3d.global_range {
                for fr in &d.frames {
                    let qf = qfield_of(fr, field);
                    if !qf.is_empty() {
                        f_lo = f_lo.min(qf.lo);
                        f_hi = f_hi.max(qf.hi);
                    }
                    bmax = bmax.max(fr.b_mag.hi);
                }
            } else if let Some(fr) = d.frames.get(frame_idx).or_else(|| d.frames.last()) {
                let qf = qfield_of(fr, field);
                if !qf.is_empty() {
                    f_lo = f_lo.min(qf.lo);
                    f_hi = f_hi.max(qf.hi);
                }
                bmax = bmax.max(fr.b_mag.hi);
            }
        }
        if !bmax.is_finite() || bmax <= 0.0 {
            bmax = 1e-6;
        }
        let (lo, hi) = if !f_lo.is_finite() || !f_hi.is_finite() {
            (0.0, 1e-6)
        } else if field.signed() {
            let m = f_lo.abs().max(f_hi.abs()).max(1e-12);
            (-m, m)
        } else {
            let lo = f_lo.min(0.0);
            let hi = f_hi.max(lo + 1e-12);
            (lo, hi)
        };
        let inv_span = 1.0 / (hi - lo).max(1e-12);
        let cm_a = |v: f32, a: u8| -> Color32 {
            let t = ((v - lo) * inv_span).clamp(0.0, 1.0);
            let c = match self.cmap {
                Some(cmap) => {
                    let x = cmap.eval(t as f64);
                    Color32::from_rgb(x[0], x[1], x[2])
                }
                None if field.signed() => {
                    let x = wbm::render::Colormap::Diverging.eval(0.08 + 0.84 * t as f64);
                    Color32::from_rgb(x[0], x[1], x[2])
                }
                None => colormap(t),
            };
            let [r, g, b, _] = c.to_srgba_unmultiplied();
            Color32::from_rgba_unmultiplied(r, g, b, a)
        };

        sc.comp = u32::MAX;
        let is_nodal = field == Mag3dField::Phi;
        for dom in &m3d.domains {
            let Some(fr) = dom.frames.get(frame_idx).or_else(|| dom.frames.last()) else { continue };
            if dom.verts.is_empty() || dom.tets.is_empty() {
                continue;
            }
            let qf = qfield_of(fr, field);
            let has_im_b = harm_sc.is_some()
                && fr.freq.is_some()
                && (!fr.bx_im.is_empty() || !fr.by_im.is_empty() || !fr.bz_im.is_empty());
            let vals = if has_im_b && field == Mag3dField::Bx {
                decode_harm_comp(&fr.bx, &fr.bx_im)
            } else if has_im_b && field == Mag3dField::By {
                decode_harm_comp(&fr.by, &fr.by_im)
            } else if has_im_b && field == Mag3dField::Bz {
                decode_harm_comp(&fr.bz, &fr.bz_im)
            } else if qf.is_empty() {
                if is_nodal { vec![0.0f32; dom.verts.len()] } else { vec![0.0f32; dom.tets.len()] }
            } else {
                qf.decode()
            };
            let b_tet = if !fr.b_mag.is_empty() { fr.b_mag.decode() } else { vec![] };

            let mut dlo = [f64::INFINITY; 3];
            let mut dhi = [f64::NEG_INFINITY; 3];
            for p in &dom.verts {
                for ax in 0..3 {
                    dlo[ax] = dlo[ax].min(p[ax] as f64);
                    dhi[ax] = dhi[ax].max(p[ax] as f64);
                }
            }
            let ext = (dhi[0] - dlo[0]).max(dhi[1] - dlo[1]).max(dhi[2] - dlo[2]).max(1e-4);

            // 1. Surface heatmap
            if show_surf && !dom.surf_tris.is_empty() {
                let mut v_non_air = vec![false; dom.verts.len()];
                let has_non_air = dom.region_names.iter().any(|n| {
                    let ln = n.to_ascii_lowercase();
                    !ln.contains("air") && !ln.contains("vacuum")
                });
                let v_val: Vec<f32> = if is_nodal {
                    for (ti, t) in dom.tets.iter().enumerate() {
                        let rid = dom.elem_region.get(ti).copied().unwrap_or(0) as usize;
                        let is_air = dom.region_names.get(rid).is_some_and(|n| {
                            let ln = n.to_ascii_lowercase();
                            ln.contains("air") || ln.contains("vacuum")
                        });
                        if !is_air {
                            for &vi in t {
                                if let Some(slot) = v_non_air.get_mut(vi as usize) {
                                    *slot = true;
                                }
                            }
                        }
                    }
                    vals.clone()
                } else {
                    let mut v_sum = vec![0.0f32; dom.verts.len()];
                    let mut v_cnt = vec![0u32; dom.verts.len()];
                    for (ti, t) in dom.tets.iter().enumerate() {
                        let val = vals.get(ti).copied().unwrap_or(0.0);
                        let rid = dom.elem_region.get(ti).copied().unwrap_or(0) as usize;
                        let is_air = dom.region_names.get(rid).is_some_and(|n| {
                            let ln = n.to_ascii_lowercase();
                            ln.contains("air") || ln.contains("vacuum")
                        });
                        for &vi in t {
                            let idx = vi as usize;
                            if idx < v_sum.len() {
                                v_sum[idx] += val;
                                v_cnt[idx] += 1;
                                if !is_air {
                                    v_non_air[idx] = true;
                                }
                            }
                        }
                    }
                    v_sum.iter().zip(&v_cnt).map(|(&s, &c)| if c > 0 { s / c as f32 } else { 0.0 }).collect()
                };
                let alpha = if self.mag3d.show_slice { 150 } else { 255 };
                sc.blend = alpha < 255;
                for st in &dom.surf_tris {
                    let idx = [st[0] as usize, st[1] as usize, st[2] as usize];
                    if idx.iter().any(|&i| i >= dom.verts.len() || i >= v_val.len()) {
                        continue;
                    }
                    if self.mag3d.skip_air_surface && has_non_air && !idx.iter().any(|&i| v_non_air[i]) {
                        continue;
                    }
                    let v = idx.map(|i| [dom.verts[i][0] as f64, dom.verts[i][1] as f64, dom.verts[i][2] as f64]);
                    let n = cross(sub(v[1], v[0]), sub(v[2], v[0]));
                    let cols = idx.map(|i| cm_a(v_val[i], alpha));
                    sc.tri_smooth(v, [n; 3], cols);
                }
            }

            // 2. Axis-aligned cut slice plane across tets
            if self.mag3d.show_slice {
                let ax = self.mag3d.slice_axis.min(2);
                let cut = dlo[ax] + (self.mag3d.slice_pos.clamp(0.01, 0.99) as f64) * (dhi[ax] - dlo[ax]);
                let alpha = (self.mag3d.slice_alpha.clamp(0.05, 1.0) * 255.0).round() as u8;
                sc.blend = alpha < 255;
                let mut normal = [0.0f64; 3];
                normal[ax] = 1.0;

                for (ti, t) in dom.tets.iter().enumerate() {
                    let pts = [0, 1, 2, 3].map(|k| {
                        let p = dom.verts[t[k] as usize];
                        [p[0] as f64, p[1] as f64, p[2] as f64]
                    });
                    let ds = pts.map(|p| p[ax] - cut);
                    let mut neg = [0usize; 4];
                    let mut pos = [0usize; 4];
                    let (mut nn, mut np) = (0usize, 0usize);
                    for (k, &d) in ds.iter().enumerate() {
                        if d < 0.0 {
                            neg[nn] = k;
                            nn += 1;
                        } else {
                            pos[np] = k;
                            np += 1;
                        }
                    }
                    if nn == 0 || np == 0 {
                        continue;
                    }
                    let lerp_edge = |i: usize, j: usize| -> ([f64; 3], Color32) {
                        let den = ds[j] - ds[i];
                        let s = if den.abs() > 1e-18 { (-ds[i] / den).clamp(0.0, 1.0) } else { 0.5 };
                        let pt = add(pts[i], scale(sub(pts[j], pts[i]), s));
                        let val = if is_nodal {
                            let vi = vals.get(t[i] as usize).copied().unwrap_or(0.0);
                            let vj = vals.get(t[j] as usize).copied().unwrap_or(0.0);
                            vi + (s as f32) * (vj - vi)
                        } else {
                            vals.get(ti).copied().unwrap_or(0.0)
                        };
                        (pt, cm_a(val, alpha))
                    };
                    if nn == 1 && np == 3 {
                        let a = neg[0];
                        let e0 = lerp_edge(a, pos[0]);
                        let e1 = lerp_edge(a, pos[1]);
                        let e2 = lerp_edge(a, pos[2]);
                        sc.tri_smooth([e0.0, e1.0, e2.0], [normal; 3], [e0.1, e1.1, e2.1]);
                    } else if nn == 3 && np == 1 {
                        let a = pos[0];
                        let e0 = lerp_edge(a, neg[0]);
                        let e1 = lerp_edge(a, neg[1]);
                        let e2 = lerp_edge(a, neg[2]);
                        sc.tri_smooth([e0.0, e1.0, e2.0], [normal; 3], [e0.1, e1.1, e2.1]);
                    } else if nn == 2 && np == 2 {
                        let q0 = lerp_edge(neg[0], pos[0]);
                        let q1 = lerp_edge(neg[0], pos[1]);
                        let q2 = lerp_edge(neg[1], pos[1]);
                        let q3 = lerp_edge(neg[1], pos[0]);
                        sc.tri_smooth([q0.0, q1.0, q2.0], [normal; 3], [q0.1, q1.1, q2.1]);
                        sc.tri_smooth([q0.0, q2.0, q3.0], [normal; 3], [q0.1, q2.1, q3.1]);
                    }
                }
            }

            // 3. 3D |B| marching-tetrahedra isosurface
            if self.mag3d.show_isosurface && b_tet.len() >= dom.tets.len() {
                let mut b_sum = vec![0.0f32; dom.verts.len()];
                let mut b_cnt = vec![0u32; dom.verts.len()];
                for (ti, t) in dom.tets.iter().enumerate() {
                    let bv = b_tet[ti];
                    for &vi in t {
                        let idx = vi as usize;
                        if idx < b_sum.len() {
                            b_sum[idx] += bv;
                            b_cnt[idx] += 1;
                        }
                    }
                }
                let b_node: Vec<f32> = b_sum
                    .iter()
                    .zip(&b_cnt)
                    .map(|(&s, &c)| if c > 0 { s / c as f32 } else { 0.0 })
                    .collect();
                let iso_frac = self.mag3d.iso_frac.clamp(0.02, 0.98);
                let iso_val = iso_frac * bmax;
                let alpha = (self.mag3d.iso_alpha.clamp(0.1, 1.0) * 255.0).round() as u8;
                let iso_col = if field == Mag3dField::BMag {
                    cm_a(iso_val, alpha)
                } else {
                    let c = colormap(iso_frac);
                    let [r, g, b, _] = c.to_srgba_unmultiplied();
                    Color32::from_rgba_unmultiplied(r, g, b, alpha)
                };
                sc.blend = alpha < 255;

                for t in &dom.tets {
                    let idxs = [t[0] as usize, t[1] as usize, t[2] as usize, t[3] as usize];
                    if idxs.iter().any(|&i| i >= dom.verts.len() || i >= b_node.len()) {
                        continue;
                    }
                    let ds = idxs.map(|i| (b_node[i] - iso_val) as f64);
                    let mut neg = [0usize; 4];
                    let mut pos = [0usize; 4];
                    let (mut nn, mut np) = (0usize, 0usize);
                    for (k, &d) in ds.iter().enumerate() {
                        if d < 0.0 {
                            neg[nn] = k;
                            nn += 1;
                        } else {
                            pos[np] = k;
                            np += 1;
                        }
                    }
                    if nn == 0 || np == 0 {
                        continue;
                    }
                    let pts = idxs.map(|i| {
                        let p = dom.verts[i];
                        [p[0] as f64, p[1] as f64, p[2] as f64]
                    });
                    // Outward orientation points from higher |B| (pos) toward lower |B| (neg)
                    let mut c_neg = [0.0; 3];
                    for &k in &neg[..nn] {
                        c_neg = add(c_neg, scale(pts[k], 1.0 / nn as f64));
                    }
                    let mut c_pos = [0.0; 3];
                    for &k in &pos[..np] {
                        c_pos = add(c_pos, scale(pts[k], 1.0 / np as f64));
                    }
                    let out_dir = sub(c_neg, c_pos);
                    let lerp_pt = |i: usize, j: usize| -> [f64; 3] {
                        let den = ds[j] - ds[i];
                        let s = if den.abs() > 1e-18 { (-ds[i] / den).clamp(0.0, 1.0) } else { 0.5 };
                        add(pts[i], scale(sub(pts[j], pts[i]), s))
                    };
                    let mut emit_iso_tri = |p0: [f64; 3], p1: [f64; 3], p2: [f64; 3]| {
                        let mut n = cross(sub(p1, p0), sub(p2, p0));
                        if dot(n, out_dir) < 0.0 {
                            n = scale(n, -1.0);
                        }
                        sc.tri_smooth([p0, p1, p2], [n; 3], [iso_col; 3]);
                    };
                    if nn == 1 && np == 3 {
                        let a = neg[0];
                        emit_iso_tri(lerp_pt(a, pos[0]), lerp_pt(a, pos[1]), lerp_pt(a, pos[2]));
                    } else if nn == 3 && np == 1 {
                        let a = pos[0];
                        emit_iso_tri(lerp_pt(a, neg[0]), lerp_pt(a, neg[1]), lerp_pt(a, neg[2]));
                    } else if nn == 2 && np == 2 {
                        let q0 = lerp_pt(neg[0], pos[0]);
                        let q1 = lerp_pt(neg[0], pos[1]);
                        let q2 = lerp_pt(neg[1], pos[1]);
                        let q3 = lerp_pt(neg[1], pos[0]);
                        emit_iso_tri(q0, q1, q2);
                        emit_iso_tri(q0, q2, q3);
                    }
                }
            }

            let need_b_vec = ((self.mag3d.show_vectors && !self.mag3d.vector_h) || self.mag3d.show_streamlines)
                && !fr.bx.is_empty()
                && !fr.by.is_empty()
                && !fr.bz.is_empty()
                && b_tet.len() >= dom.tets.len();
            let b_vecs = if need_b_vec {
                if has_im_b {
                    Some((
                        decode_harm_comp(&fr.bx, &fr.bx_im),
                        decode_harm_comp(&fr.by, &fr.by_im),
                        decode_harm_comp(&fr.bz, &fr.bz_im),
                    ))
                } else {
                    Some((fr.bx.decode(), fr.by.decode(), fr.bz.decode()))
                }
            } else {
                None
            };
            let h_vecs = if self.mag3d.show_vectors
                && self.mag3d.vector_h
                && !fr.hx.is_empty()
                && !fr.hy.is_empty()
                && !fr.hz.is_empty()
            {
                let hx = fr.hx.decode();
                let hy = fr.hy.decode();
                let hz = fr.hz.decode();
                let hmax = fr.h_mag.hi.max(1e-6);
                Some((hx, hy, hz, hmax))
            } else {
                None
            };
            let b_color = |bm: f32, alpha: u8| -> Color32 {
                if field == Mag3dField::BMag {
                    cm_a(bm, alpha)
                } else {
                    let t = (bm / bmax).clamp(0.0, 1.0);
                    let c = colormap(t);
                    let [r, g, b, _] = c.to_srgba_unmultiplied();
                    Color32::from_rgba_unmultiplied(r, g, b, alpha)
                }
            };

            // 4. 3D B or H vector glyphs
            if self.mag3d.show_vectors {
                let step = (dom.tets.len() / self.mag3d.max_vectors.max(1)).max(1);
                let arrow_len = ext * 0.065;
                if let Some((ref hx, ref hy, ref hz, hmax)) = h_vecs {
                    for (ti, t) in dom.tets.iter().enumerate().step_by(step) {
                        let hm = (hx[ti] * hx[ti] + hy[ti] * hy[ti] + hz[ti] * hz[ti]).sqrt();
                        if hm < 0.02 * hmax {
                            continue;
                        }
                        let mut c = [0.0f64; 3];
                        for &vi in t {
                            let p = dom.verts[vi as usize];
                            c[0] += p[0] as f64 * 0.25;
                            c[1] += p[1] as f64 * 0.25;
                            c[2] += p[2] as f64 * 0.25;
                        }
                        let dir = [hx[ti] as f64 / hm as f64, hy[ti] as f64 / hm as f64, hz[ti] as f64 / hm as f64];
                        let l = arrow_len * (0.35 + 0.65 * (hm / hmax).sqrt() as f64);
                        let tip = add(c, scale(dir, l));
                        let col = if field == Mag3dField::HMag {
                            cm_a(hm, 235)
                        } else {
                            let tc = colormap((hm / hmax).clamp(0.0, 1.0));
                            let [r, g, b, _] = tc.to_srgba_unmultiplied();
                            Color32::from_rgba_unmultiplied(r, g, b, 235)
                        };
                        sc.line(&[c, tip], Stroke::new(1.5, col));
                        let up = if dir[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
                        let ortho = norm(cross(dir, up));
                        let head_b = sub(tip, scale(dir, l * 0.28));
                        let w = l * 0.14;
                        sc.line(&[tip, add(head_b, scale(ortho, w))], Stroke::new(1.3, col));
                        sc.line(&[tip, sub(head_b, scale(ortho, w))], Stroke::new(1.3, col));
                    }
                } else if let Some((ref bx, ref by, ref bz)) = b_vecs {
                    for (ti, t) in dom.tets.iter().enumerate().step_by(step) {
                        let bm = if has_im_b {
                            (bx[ti] * bx[ti] + by[ti] * by[ti] + bz[ti] * bz[ti]).sqrt()
                        } else {
                            b_tet[ti]
                        };
                        if bm < 0.02 * bmax {
                            continue;
                        }
                        let mut c = [0.0f64; 3];
                        for &vi in t {
                            let p = dom.verts[vi as usize];
                            c[0] += p[0] as f64 * 0.25;
                            c[1] += p[1] as f64 * 0.25;
                            c[2] += p[2] as f64 * 0.25;
                        }
                        let dir = [bx[ti] as f64 / bm as f64, by[ti] as f64 / bm as f64, bz[ti] as f64 / bm as f64];
                        let l = arrow_len * (0.35 + 0.65 * (bm / bmax).sqrt() as f64);
                        let tip = add(c, scale(dir, l));
                        let col = b_color(bm, 235);
                        sc.line(&[c, tip], Stroke::new(1.5, col));
                        let up = if dir[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
                        let ortho = norm(cross(dir, up));
                        let head_b = sub(tip, scale(dir, l * 0.28));
                        let w = l * 0.14;
                        sc.line(&[tip, add(head_b, scale(ortho, w))], Stroke::new(1.3, col));
                        sc.line(&[tip, sub(head_b, scale(ortho, w))], Stroke::new(1.3, col));
                    }
                }
            }

            // 5. 3D RK4 B-field streamlines (seeded around magnets/coils/cores or domain box)
            if self.mag3d.show_streamlines
                && let Some((ref bx, ref by, ref bz)) = b_vecs
            {
                // Smooth vertex-averaged B field for C0 barycentric interpolation inside tets
                let nv = dom.verts.len();
                let mut bn = vec![[0.0f64; 3]; nv];
                let mut bc = vec![0u32; nv];
                for (ti, t) in dom.tets.iter().enumerate() {
                    let b = [bx[ti] as f64, by[ti] as f64, bz[ti] as f64];
                    for &vi in t {
                        let idx = vi as usize;
                        if idx < nv {
                            bn[idx][0] += b[0];
                            bn[idx][1] += b[1];
                            bn[idx][2] += b[2];
                            bc[idx] += 1;
                        }
                    }
                }
                for i in 0..nv {
                    if bc[i] > 0 {
                        let inv = 1.0 / bc[i] as f64;
                        bn[i][0] *= inv;
                        bn[i][1] *= inv;
                        bn[i][2] *= inv;
                    }
                }

                // Uniform 12×12×12 spatial hash over domain AABB for fast point-in-tet lookup
                const GN: usize = 12;
                let span = [
                    (dhi[0] - dlo[0]).max(1e-9),
                    (dhi[1] - dlo[1]).max(1e-9),
                    (dhi[2] - dlo[2]).max(1e-9),
                ];
                let cell_idx = |x: f64, lo: f64, sp: f64| -> usize {
                    (((x - lo) / sp) * (GN as f64)).floor().clamp(0.0, (GN - 1) as f64) as usize
                };
                let mut grid: Vec<Vec<usize>> = vec![Vec::new(); GN * GN * GN];
                for (ti, t) in dom.tets.iter().enumerate() {
                    let mut tlo = [f64::INFINITY; 3];
                    let mut thi = [f64::NEG_INFINITY; 3];
                    for &vi in t {
                        let p = dom.verts[vi as usize];
                        for ax in 0..3 {
                            tlo[ax] = tlo[ax].min(p[ax] as f64);
                            thi[ax] = thi[ax].max(p[ax] as f64);
                        }
                    }
                    let ix0 = cell_idx(tlo[0], dlo[0], span[0]);
                    let ix1 = cell_idx(thi[0], dlo[0], span[0]);
                    let iy0 = cell_idx(tlo[1], dlo[1], span[1]);
                    let iy1 = cell_idx(thi[1], dlo[1], span[1]);
                    let iz0 = cell_idx(tlo[2], dlo[2], span[2]);
                    let iz1 = cell_idx(thi[2], dlo[2], span[2]);
                    for iz in iz0..=iz1 {
                        for iy in iy0..=iy1 {
                            for ix in ix0..=ix1 {
                                grid[(iz * GN + iy) * GN + ix].push(ti);
                            }
                        }
                    }
                }

                let eval_in_tet = |ti: usize, p: [f64; 3]| -> Option<[f64; 3]> {
                    let t = dom.tets[ti];
                    let v0 = dom.verts[t[0] as usize];
                    let v1 = dom.verts[t[1] as usize];
                    let v2 = dom.verts[t[2] as usize];
                    let v3 = dom.verts[t[3] as usize];
                    let p0 = [v0[0] as f64, v0[1] as f64, v0[2] as f64];
                    let e1 = [v1[0] as f64 - p0[0], v1[1] as f64 - p0[1], v1[2] as f64 - p0[2]];
                    let e2 = [v2[0] as f64 - p0[0], v2[1] as f64 - p0[1], v2[2] as f64 - p0[2]];
                    let e3 = [v3[0] as f64 - p0[0], v3[1] as f64 - p0[1], v3[2] as f64 - p0[2]];
                    let det = dot(e1, cross(e2, e3));
                    if det.abs() < 1e-24 {
                        return None;
                    }
                    let inv = 1.0 / det;
                    let dp = sub(p, p0);
                    let w1 = dot(dp, cross(e2, e3)) * inv;
                    let w2 = dot(e1, cross(dp, e3)) * inv;
                    let w3 = dot(e1, cross(e2, dp)) * inv;
                    let w0 = 1.0 - w1 - w2 - w3;
                    if w0 < -1e-3 || w1 < -1e-3 || w2 < -1e-3 || w3 < -1e-3 {
                        return None;
                    }
                    let b0 = bn[t[0] as usize];
                    let b1 = bn[t[1] as usize];
                    let b2 = bn[t[2] as usize];
                    let b3 = bn[t[3] as usize];
                    Some([
                        w0 * b0[0] + w1 * b1[0] + w2 * b2[0] + w3 * b3[0],
                        w0 * b0[1] + w1 * b1[1] + w2 * b2[1] + w3 * b3[1],
                        w0 * b0[2] + w1 * b1[2] + w2 * b2[2] + w3 * b3[2],
                    ])
                };

                let sample_b = |p: [f64; 3], hint: &mut Option<usize>| -> Option<[f64; 3]> {
                    for ax in 0..3 {
                        if p[ax] < dlo[ax] || p[ax] > dhi[ax] {
                            return None;
                        }
                    }
                    if let Some(ti) = *hint
                        && let Some(b) = eval_in_tet(ti, p)
                    {
                        return Some(b);
                    }
                    let ix = cell_idx(p[0], dlo[0], span[0]);
                    let iy = cell_idx(p[1], dlo[1], span[1]);
                    let iz = cell_idx(p[2], dlo[2], span[2]);
                    for &ti in &grid[(iz * GN + iy) * GN + ix] {
                        if let Some(b) = eval_in_tet(ti, p) {
                            *hint = Some(ti);
                            return Some(b);
                        }
                    }
                    None
                };

                // Seed selection: prioritize magnets/coils/cores/non-air regions, then high-|B| tets
                let is_source_reg = |rid: usize| -> bool {
                    dom.region_names.get(rid).is_some_and(|n| {
                        let ln = n.to_ascii_lowercase();
                        !ln.contains("air") && !ln.contains("vacuum")
                    })
                };
                let mut cand_primary: Vec<usize> = Vec::new();
                let mut cand_fallback: Vec<usize> = Vec::new();
                for (ti, &bm) in b_tet.iter().enumerate() {
                    if bm < 0.04 * bmax {
                        continue;
                    }
                    let rid = dom.elem_region.get(ti).copied().unwrap_or(0) as usize;
                    if is_source_reg(rid) {
                        cand_primary.push(ti);
                    } else if bm >= 0.10 * bmax {
                        cand_fallback.push(ti);
                    }
                }
                let pool = if cand_primary.len() >= 4 {
                    &cand_primary
                } else if !cand_fallback.is_empty() {
                    &cand_fallback
                } else {
                    &cand_primary
                };
                let n_seeds = self.mag3d.n_streamlines.clamp(4, 120);
                let mut seeds: Vec<(usize, [f64; 3])> = Vec::with_capacity(n_seeds);
                if !pool.is_empty() {
                    let stride = (pool.len() / n_seeds).max(1);
                    for &ti in pool.iter().step_by(stride).take(n_seeds) {
                        let t = dom.tets[ti];
                        let mut c = [0.0f64; 3];
                        for &vi in &t {
                            let p = dom.verts[vi as usize];
                            c[0] += p[0] as f64 * 0.25;
                            c[1] += p[1] as f64 * 0.25;
                            c[2] += p[2] as f64 * 0.25;
                        }
                        seeds.push((ti, c));
                    }
                }

                let ds = ext * 0.016;
                let max_steps = 85usize;
                let b_min = (0.005 * bmax as f64).max(1e-12);
                let rk4_dir = |p: [f64; 3], sgn: f64, hint: &mut Option<usize>| -> Option<([f64; 3], f64)> {
                    let b = sample_b(p, hint)?;
                    let bm = dot(b, b).sqrt();
                    if bm < b_min {
                        return None;
                    }
                    Some((scale(b, sgn / bm), bm))
                };
                let trace_branch = |seed_ti: usize, seed: [f64; 3], sgn: f64| -> Vec<([f64; 3], f32)> {
                    let mut pts = Vec::with_capacity(max_steps);
                    let mut p = seed;
                    let mut hint = Some(seed_ti);
                    for step in 0..max_steps {
                        let Some((k1, bm1)) = rk4_dir(p, sgn, &mut hint) else { break };
                        if step == 0 {
                            pts.push((p, bm1 as f32));
                        }
                        let Some((k2, _)) = rk4_dir(add(p, scale(k1, 0.5 * ds)), sgn, &mut hint) else { break };
                        let Some((k3, _)) = rk4_dir(add(p, scale(k2, 0.5 * ds)), sgn, &mut hint) else { break };
                        let Some((k4, bm4)) = rk4_dir(add(p, scale(k3, ds)), sgn, &mut hint) else { break };
                        let dp = scale(
                            add(add(k1, scale(add(k2, k3), 2.0)), k4),
                            ds / 6.0,
                        );
                        let pn = add(p, dp);
                        pts.push((pn, bm4 as f32));
                        p = pn;
                        if step >= 8 {
                            let d_seed = sub(p, seed);
                            if dot(d_seed, d_seed) < (1.25 * ds) * (1.25 * ds) {
                                break;
                            }
                        }
                    }
                    pts
                };

                for (seed_ti, seed) in seeds {
                    let mut bwd = trace_branch(seed_ti, seed, -1.0);
                    let fwd = trace_branch(seed_ti, seed, 1.0);
                    bwd.reverse();
                    let mut full = bwd;
                    if !full.is_empty() && !fwd.is_empty() {
                        full.extend_from_slice(&fwd[1..]);
                    } else {
                        full.extend_from_slice(&fwd);
                    }
                    if full.len() < 2 {
                        continue;
                    }
                    for w in full.windows(2) {
                        let bm = 0.5 * (w[0].1 + w[1].1);
                        sc.line(&[w[0].0, w[1].0], Stroke::new(1.7, b_color(bm, 230)));
                    }
                    // Mid-streamline directional arrowhead along +B
                    let mid = full.len() / 2;
                    let p0 = full[mid - 1].0;
                    let p1 = full[mid].0;
                    let seg = sub(p1, p0);
                    let sl = dot(seg, seg).sqrt();
                    if sl > 1e-12 {
                        let dir = scale(seg, 1.0 / sl);
                        let up = if dir[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
                        let ortho = norm(cross(dir, up));
                        let hl = ext * 0.024;
                        let base = sub(p1, scale(dir, hl));
                        let col = b_color(full[mid].1, 245);
                        sc.line(&[p1, add(base, scale(ortho, hl * 0.45))], Stroke::new(1.5, col));
                        sc.line(&[p1, sub(base, scale(ortho, hl * 0.45))], Stroke::new(1.5, col));
                    }
                }
            }
        }
        sc.blend = false;
        Some((field.label(), lo, hi))
    }

    /// Hash of everything the image (and the overlay built with it) depends on.
    #[allow(clippy::too_many_arguments)]
    fn frame_key(&self, visuals: &[Visual], snap: &Snapshot, reference: &Snapshot, o: &DrawOpts, rect: Rect, px: (usize, usize), dark: bool, gpu: bool) -> u64 {
        let mut k = KeyHasher { h: 0x243F_6A88_85A3_08D3, seen: HashSet::new() };
        for x in [self.yaw, self.pitch, self.dist] {
            k.f64(x);
        }
        k.pod(&self.target);
        k.u64(self.field as u64);
        k.u64(self.show_names as u64 | (self.show_ground as u64) << 1 | (self.show_axes as u64) << 2 | (dark as u64) << 3 | (gpu as u64) << 4 | (self.show_glyphs as u64) << 5 | (self.ortho as u64) << 6);
        k.str(self.cmap.map(|c| c.name()).unwrap_or(""));
        for x in [rect.min.x, rect.min.y, rect.max.x, rect.max.y] {
            k.f32(x);
        }
        k.u64(px.0 as u64);
        k.u64(px.1 as u64);
        k.u64(visuals.len() as u64);
        for v in visuals {
            k.visual(v);
        }
        k.snapshot(snap);
        if std::ptr::eq(snap, reference) {
            k.u64(1);
        } else {
            k.pod(&reference.bodies);
            k.pod(&reference.nodes);
            for m in &reference.mp {
                k.pod(m);
            }
        }
        k.f32(o.t_range.0);
        k.f32(o.t_range.1);
        k.pod(&o.highlight);
        for (c, col) in &o.comp_colors {
            k.u64(*c as u64);
            k.color(*col);
        }
        for (v, t, c, shade) in &o.surfaces {
            k.pod(v);
            k.pod(t);
            k.pod(c);
            k.u64(*shade as u64);
        }
        for (a, b, c) in &o.lines3d {
            k.pod(a);
            k.pod(b);
            k.color(*c);
        }
        match o.values {
            Some(nv) => {
                k.pod(&nv.global);
                for m in nv.mp.iter().chain(&nv.elem) {
                    k.pod(m);
                }
                k.u64((nv.mp.len() as u64) << 32 | nv.elem.len() as u64);
                k.f32(nv.range.0);
                k.f32(nv.range.1);
            }
            None => k.u64(0),
        }
        if let Some((a, b)) = o.bounds {
            k.pod(&a);
            k.pod(&b);
        }
        for (v, t, c, n) in &o.meshes {
            k.pod(v);
            k.pod(t);
            k.pod(c);
            k.pod(n);
        }
        k.u64(o.paint.map_or(0, |p| p.key ^ 0x9E37_79B9_7F4A_7C15));
        k.u64(o.dots.len() as u64);
        for (p, c, d) in &o.dots {
            k.pod(p);
            k.color(*c);
            k.f32(*d);
        }
        for (p, c, w) in &o.polylines {
            k.pod(p);
            k.color(*c);
            k.f32(*w);
        }
        if let Some(cad) = o.cad_preview {
            k.u64(1);
            k.u64(cad.mesh.verts.len() as u64);
            k.u64(cad.mesh.tris.len() as u64);
            k.u64(cad.mesh.edge_segs.len() as u64);
            k.u64(cad.mesh.vertices.len() as u64);
            k.pod(&cad.mesh.verts);
            k.pod(&cad.mesh.tris);
            k.pod(&cad.mesh.face_ids);
            k.pod(&cad.mesh.edge_pts);
            k.pod(&cad.mesh.edge_segs);
            k.pod(&cad.mesh.edge_ids);
            k.pod(&cad.mesh.vertices);
            k.color(cad.base_color);
            for (fid, col) in cad.face_colors {
                k.u64(*fid as u64);
                k.color(*col);
            }
            k.pod(cad.highlight_faces);
            k.pod(cad.highlight_edges);
            k.pod(cad.highlight_vertices);
            k.u64(cad.pick_mode.map(|m| m as u64 + 1).unwrap_or(0) | ((cad.show_edges as u64) << 8) | ((cad.show_vertices as u64) << 9));
        } else {
            k.u64(0);
        }
        if let Some(m3d) = o.mag_3d {
            k.u64(m3d.domains.as_ptr() as u64);
            k.u64(m3d.domains.len() as u64);
            k.u64(o.mag_3d_frame as u64);
            for d in &m3d.domains {
                k.u64(d.frames.len() as u64);
                if let Some(fr) = d.frames.get(o.mag_3d_frame).or_else(|| d.frames.last()) {
                    k.u64(fr.t.to_bits());
                    k.f32(fr.b_mag.hi);
                }
            }
            if let Some(ph) = o.mag_3d_phase && self.mag3d.animate_harmonic {
                k.u64(((ph * 60.0).round() as i64) as u64);
            }
            k.u64(
                self.mag3d.show_surface as u64
                    | ((self.mag3d.skip_air_surface as u64) << 1)
                    | ((self.mag3d.show_slice as u64) << 2)
                    | ((self.mag3d.show_vectors as u64) << 3)
                    | ((self.mag3d.global_range as u64) << 4)
                    | ((self.mag3d.show_streamlines as u64) << 5)
                    | ((self.mag3d.show_isosurface as u64) << 6)
                    | ((self.mag3d.vector_h as u64) << 7)
                    | ((self.mag3d.animate_harmonic as u64) << 12)
                    | ((self.mag3d.slice_axis as u64) << 8)
                    | ((self.mag3d.field as u64) << 16),
            );
            k.f32(self.mag3d.slice_pos);
            k.f32(self.mag3d.slice_alpha);
            k.u64(self.mag3d.max_vectors as u64);
            k.u64(self.mag3d.n_streamlines as u64);
            k.f32(self.mag3d.iso_frac);
            k.f32(self.mag3d.iso_alpha);
            k.u64(self.mag3d.active_domain.map(|i| i as u64 + 1).unwrap_or(0));
        } else {
            k.u64(0);
        }
        k.h
    }

    pub fn show(&mut self, ui: &mut egui::Ui, visuals: &[Visual], snap: &Snapshot, o: &DrawOpts) -> ViewEvents {
        let reference = o.reference.unwrap_or(snap);
        if !self.fitted
            && let Some((lo, hi)) = bbox_opts_valid(visuals, reference, o)
        {
            self.fit_box(lo, hi);
            if let Some(c) = o.orbit_center {
                self.target = c;
            }
        }
        if let Some(c) = o.orbit_center
            && !self.user_panned
        {
            self.target = c;
        }
        if self.follow {
            let tracked = |v: &&Visual| matches!(v, Visual::Body { comp, .. } | Visual::Mesh { comp, .. } | Visual::Particles { comp, .. } if Some(*comp) == self.track);
            let (lo, hi) = if self.track.is_some() && visuals.iter().any(|v| tracked(&v)) { bbox_iter(visuals.iter().filter(tracked), snap) } else { bbox_opts(visuals, snap, o) };
            self.target = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
        }
        let mut ev = ViewEvents::default();
        let avail = ui.available_size().max(Vec2::new(100.0, 100.0));
        let (resp, painter) = ui.allocate_painter(avail, Sense::click_and_drag());
        let rect = resp.rect;
        let dark = ui.visuals().dark_mode;
        let bg = if dark { Color32::from_rgb(24, 26, 31) } else { Color32::from_rgb(236, 238, 242) };
        painter.rect_filled(rect, 0.0, bg);
        let shift = ui.input(|i| i.modifiers.shift);
        let primary_tool = o.paint_mode || o.box_select;
        let orbit_btn = if primary_tool { egui::PointerButton::Secondary } else { egui::PointerButton::Primary };
        let mut moved = false;
        if resp.dragged_by(orbit_btn) && !shift {
            let d = resp.drag_delta();
            self.yaw -= d.x as f64 * 0.008;
            self.pitch = (self.pitch + d.y as f64 * 0.008).clamp(-1.5, 1.5);
            moved |= d != Vec2::ZERO;
        }
        let (r, u, f, mut eye) = self.basis();
        let pan = resp.dragged_by(egui::PointerButton::Middle) || (resp.dragged_by(orbit_btn) && shift) || (!primary_tool && resp.dragged_by(egui::PointerButton::Secondary));
        if pan {
            let d = resp.drag_delta();
            if d != Vec2::ZERO {
                let k = self.dist * 0.0015;
                self.target = add(self.target, add(scale(r, -d.x as f64 * k), scale(u, d.y as f64 * k)));
                self.user_panned = true;
                moved = true;
            }
        }
        ev.hovered = resp.hovered();
        if resp.hovered() {
            let s = ui.input(|i| i.smooth_scroll_delta.y + (i.zoom_delta() - 1.0) * 200.0);
            if s != 0.0 {
                self.dist *= (-(s as f64) * 0.002).exp();
                moved = true;
            }
        }
        if resp.double_clicked() {
            if let Some((lo, hi)) = bbox_opts_valid(visuals, snap, o) {
                self.fit_box(lo, hi);
            }
            if let Some(c) = o.orbit_center {
                self.target = c;
                self.user_panned = false;
            }
        }
        let now = ui.input(|i| i.time);
        if moved {
            self.last_motion = now;
        }
        let focal = rect.width().min(rect.height()) as f64 * 0.5 / (0.5f64 * 0.8).tan();
        let (ortho_scale, ortho_inv_far) = if self.ortho {
            let (lo, hi) = bbox_opts(visuals, reference, o);
            let rad = 0.5 * dot(sub(hi, lo), sub(hi, lo)).sqrt().max(1e-4);
            let eye_dist = self.dist.max(rad * 4.0 + rad.max(1e-3));
            eye = sub(self.target, scale(f, eye_dist));
            (focal / self.dist.max(1e-9), 0.5 / eye_dist)
        } else {
            (0.0, 0.0)
        };
        let cam = Cam { eye, r, u, f, focal, ortho: self.ortho, ortho_scale, ortho_inv_far, c: rect.center(), view: rect };
        let tc = if dark { Color32::WHITE } else { Color32::BLACK };
        let painter = painter.with_clip_rect(rect);

        // resolution: full on the GPU; the software renderer caps the pixel count, lower while the
        // camera moves or an animation plays
        let ppp = ui.ctx().pixels_per_point();
        let use_gpu = !self.gpu_failed && view3d_gpu::available();
        let low_res = !use_gpu && (o.animating || now - self.last_motion < 0.25);
        let budget = if low_res { 1.5e6 } else { 4.0e6 };
        let px_scale = if use_gpu { ppp } else { ppp.min((budget / (rect.width() * rect.height()).max(1.0)).sqrt()).max(0.5) };
        let (wpx, hpx) = ((rect.width() * px_scale).round().max(1.0) as usize, (rect.height() * px_scale).round().max(1.0) as usize);
        let key = self.frame_key(visuals, snap, reference, o, rect, (wpx, hpx), dark, use_gpu);
        if self.frame.as_ref().is_none_or(|fr| fr.key != key) {
            let (sc, legend) = self.build_scene(&cam, visuals, snap, reference, o, dark);
            let mut shown = None;
            if use_gpu {
                let gv = self.gpu.get_or_insert_with(GpuView::default);
                match gv.render(&sc, rect.min, wpx as u32, hpx as u32, px_scale, bg) {
                    Ok(id) => shown = Some((id, true)),
                    Err(e) => {
                        eprintln!("3D view: GPU rendering failed, switching to the software renderer: {e}");
                        self.gpu_failed = true;
                        self.gpu = None;
                    }
                }
            }
            let (tex, on_gpu) = match shown {
                Some(s) => s,
                None => {
                    // z-buffered software rasterization, shown as a texture
                    let (img, pick) = zbuffer_image(&sc, rect.min, wpx, hpx, px_scale, bg, true);
                    self.cpu_pick = pick;
                    let id = match &mut self.tex {
                        Some(t) => {
                            t.set(img, egui::TextureOptions::LINEAR);
                            t.id()
                        }
                        None => {
                            let t = ui.ctx().load_texture("view3d", img, egui::TextureOptions::LINEAR);
                            let id = t.id();
                            self.tex = Some(t);
                            id
                        }
                    };
                    (id, false)
                }
            };
            let mut anchors: HashMap<u32, Pos2> = HashMap::new();
            for (c, p) in &sc.anchors {
                anchors.entry(*c).or_insert(*p);
            }
            self.frame = Some(Frame { key, cam, labels: sc.labels, anchors, legend, overlay: sc.overlay, tex, on_gpu, low_res });
        }
        let Some(fr) = self.frame.as_ref() else { return ev };
        if fr.low_res && !o.animating {
            // sharpen once the camera rests
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(260));
        }

        // picking: the component / sub-entity and depth of the pixel under the cursor
        if let Some(pp) = resp.hover_pos() {
            let hit = if fr.on_gpu {
                let (x, y) = (((pp.x - rect.min.x) * ppp).clamp(0.0, wpx as f32 - 1.0) as u32, ((pp.y - rect.min.y) * ppp).clamp(0.0, hpx as f32 - 1.0) as u32);
                match self.gpu.as_mut() {
                    Some(g) => {
                        let (hit, fresh) = g.pick(x, y);
                        if !fresh {
                            ui.ctx().request_repaint();
                        }
                        hit
                    }
                    None => None,
                }
            } else {
                self.cpu_pick.as_ref().and_then(|p| p.lookup(pp))
            };
            let surf_hit = hit.filter(|h| h.0 != BG_ID && h.1 > 0.0 && h.1.is_finite());
            // Check explicit pick_points (vertices or mesh nodes) within 9 px first, respecting surface occlusion
            let mut pt_hit: Option<([f64; 3], u32, f32)> = None;
            if !o.pick_points.is_empty() {
                let max_z = surf_hit.map(|h| h.1 as f64 * 1.03).unwrap_or(f64::INFINITY);
                for &(wp, raw_id) in o.pick_points {
                    if let Some((sp, z)) = fr.cam.p(wp) {
                        if z <= max_z {
                            let d = sp.distance(pp);
                            if d <= 9.0 && pt_hit.is_none_or(|(_, _, bd)| d < bd) {
                                pt_hit = Some((wp, raw_id, d));
                            }
                        }
                    }
                }
            }
            if let Some((wp, raw_id, _)) = pt_hit {
                ev.hover_point = Some(wp);
                ev.hovered_sub = PickSubId::unpack(raw_id);
                if resp.clicked() {
                    ev.clicked_sub = ev.hovered_sub;
                    ev.clicked = Some(raw_id);
                }
            } else {
                match surf_hit {
                    Some((comp, z)) => {
                        ev.hover_point = Some(fr.cam.unproject(pp, z as f64));
                        ev.hovered_sub = PickSubId::unpack(comp);
                        if resp.clicked() {
                            if comp != u32::MAX {
                                ev.clicked_sub = ev.hovered_sub;
                                ev.clicked = Some(comp);
                            } else {
                                ev.clicked_empty = true;
                            }
                        }
                    }
                    None if resp.clicked() => ev.clicked_empty = true,
                    None => {}
                }
            }
        }
        ev.dragging_primary = resp.is_pointer_button_down_on() && ui.input(|i| i.pointer.primary_down());

        let mut active_box: Option<Rect> = None;
        if o.box_select {
            if resp.drag_started_by(egui::PointerButton::Primary) {
                self.box_start = resp.interact_pointer_pos();
            }
            if let Some(a) = self.box_start {
                let cur = resp.interact_pointer_pos().or(resp.hover_pos()).unwrap_or(a);
                let r = Rect::from_two_pos(a, cur);
                if resp.drag_stopped_by(egui::PointerButton::Primary) || !ui.input(|i| i.pointer.primary_down()) {
                    self.box_start = None;
                    if r.width() > 3.0 || r.height() > 3.0 {
                        ev.box_selected = Some(r);
                        for &(wp, raw_id) in o.pick_points {
                            if let Some((sp, _)) = fr.cam.p(wp)
                                && r.contains(sp)
                            {
                                ev.box_selected_ids.push(raw_id);
                            }
                        }
                    }
                } else {
                    active_box = Some(r);
                }
            }
        } else {
            self.box_start = None;
        }

        painter.image(fr.tex, rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        if let Some(r) = active_box {
            painter.rect_filled(r, 0.0, Color32::from_rgba_unmultiplied(90, 165, 255, 45));
            painter.rect_stroke(r, 0.0, Stroke::new(1.5, Color32::from_rgb(90, 165, 255)), egui::StrokeKind::Inside);
        }
        // overlay markers (no depth)
        for (pts, s) in &fr.overlay {
            painter.add(Shape::line(pts.clone(), *s));
        }
        // force / moment vectors (drawn on top)
        for (p, v, col, moment) in &o.arrows {
            let (Some(a), Some(b)) = (cam.p(*p), cam.p(add(*p, *v))) else { continue };
            let (a, b) = (a.0, b.0);
            let d = b - a;
            if d.length() < 2.0 {
                continue;
            }
            painter.line_segment([a, b], Stroke::new(2.5, *col));
            let u = d.normalized();
            let n = Vec2::new(-u.y, u.x);
            let h = (d.length() * 0.25).clamp(5.0, 12.0);
            let head = |tip: Pos2| {
                painter.add(Shape::convex_polygon(vec![tip, tip - u * h + n * h * 0.45, tip - u * h - n * h * 0.45], *col, Stroke::NONE));
            };
            head(b);
            if *moment {
                head(b - u * h * 0.9);
            }
            painter.circle_filled(a, 2.5, *col);
        }
        for (p, c, r) in &o.points {
            if let Some(s) = cam.p(*p) {
                painter.circle_filled(s.0, *r, *c);
            }
        }
        draw_labels(&painter, rect, fr.labels.clone(), dark);
        if !o.overlay.is_empty() {
            painter.text(rect.left_top() + Vec2::new(10.0, 8.0), Align2::LEFT_TOP, &o.overlay, FontId::monospace(13.0), tc);
        }
        let cmap = self.cmap;
        let cm = move |t: f32| -> Color32 {
            match cmap {
                Some(c) => {
                    let x = c.eval(t as f64);
                    Color32::from_rgb(x[0], x[1], x[2])
                }
                None => colormap(t),
            }
        };
        for (i, (lab, lo, hi)) in o.legends.iter().enumerate() {
            // to the left of the main legend, one column per legend
            let r2 = Rect::from_min_max(rect.min, Pos2::new(rect.right() - 84.0 * (i + 1) as f32, rect.bottom()));
            draw_legend(&painter, r2, lab, *lo, *hi, tc, &cm);
        }
        if let Some((lab, lo, hi)) = &o.legend {
            draw_legend(&painter, rect, lab, *lo, *hi, tc, &cm);
        } else if let Some((lab, lo, hi)) = fr.legend {
            // the scalar field's legend carries the field's own name
            let lab = if lab == "\u{1}field" { if o.field_label.is_empty() { "field" } else { o.field_label.as_str() } } else { lab };
            draw_legend(&painter, rect, lab, lo, hi, tc, &cm);
        }
        // value tags: stacked boxes at the component, the rest listed in the corner
        let mut stack: HashMap<u32, f32> = Default::default();
        let mut corner_y = rect.top() + 30.0;
        let tag_bg = if dark { Color32::from_rgba_unmultiplied(20, 22, 28, 210) } else { Color32::from_rgba_unmultiplied(255, 255, 255, 220) };
        for (c, t, col) in &o.tags {
            let at = c.and_then(|c| fr.anchors.get(&c).copied().map(|p| (c, p)));
            let galley = painter.layout_no_wrap(t.clone(), FontId::monospace(12.0), *col);
            let pos = match at {
                Some((c, p)) => {
                    let k = stack.entry(c).or_insert(0.0);
                    let q = p + Vec2::new(14.0, -24.0 - *k);
                    *k += galley.size().y + 6.0;
                    painter.line_segment([p, q + Vec2::new(0.0, galley.size().y)], Stroke::new(1.0, col.gamma_multiply(0.6)));
                    q
                }
                None => {
                    let q = Pos2::new(rect.left() + 10.0, corner_y);
                    corner_y += galley.size().y + 6.0;
                    q
                }
            };
            let r = Rect::from_min_size(pos, galley.size()).expand(3.0);
            painter.rect_filled(r, 3.0, tag_bg);
            painter.rect_stroke(r, 3.0, Stroke::new(1.0, col.gamma_multiply(0.7)), egui::StrokeKind::Inside);
            painter.galley(pos, galley, *col);
        }
        let hint = o.hint.clone().unwrap_or_else(|| "drag: orbit · shift/right-drag: pan · scroll: zoom · double-click: fit".into());
        painter.text(rect.left_bottom() + Vec2::new(10.0, -8.0), Align2::LEFT_BOTTOM, hint, FontId::proportional(11.0), Color32::GRAY);
        ev
    }

    fn basis(&self) -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
        let (cp, sp) = (self.pitch.cos(), self.pitch.sin());
        let (cy, sy) = (self.yaw.cos(), self.yaw.sin());
        let eye = add(self.target, scale([cp * cy, cp * sy, sp], self.dist));
        let f = norm(sub(self.target, eye));
        let r = norm(cross(f, [0.0, 0.0, 1.0]));
        let u = cross(r, f);
        (r, u, f, eye)
    }
}

fn draw_legend(painter: &egui::Painter, rect: Rect, label: &str, lo: f32, hi: f32, tc: Color32, cm: &dyn Fn(f32) -> Color32) {
    let h = 160.0;
    let bar = Rect::from_min_size(Pos2::new(rect.right() - 34.0, rect.top() + 30.0), Vec2::new(14.0, h));
    let n = 32;
    for i in 0..n {
        let t0 = i as f32 / n as f32;
        let y1 = bar.bottom() - t0 * h;
        let y0 = bar.bottom() - (i + 1) as f32 / n as f32 * h;
        painter.rect_filled(Rect::from_min_max(Pos2::new(bar.left(), y0), Pos2::new(bar.right(), y1)), 0.0, cm(t0 + 0.5 / n as f32));
    }
    let f = |v: f32| super::viewkit::fmt2(v as f64);
    painter.text(bar.left_top() + Vec2::new(-4.0, 0.0), Align2::RIGHT_CENTER, f(hi), FontId::proportional(11.0), tc);
    painter.text(bar.left_bottom() + Vec2::new(-4.0, 0.0), Align2::RIGHT_CENTER, f(lo), FontId::proportional(11.0), tc);
    // the label over the bar, wrapped to the width of a legend column and kept inside the view
    let g = painter.layout(label.to_string(), FontId::proportional(11.0), tc, 78.0);
    let x = (bar.center().x - 0.5 * g.size().x).min(rect.right() - 4.0 - g.size().x);
    painter.galley(Pos2::new(x, bar.top() - 4.0 - g.size().y), g, tc);
}

/// Renders `visuals` at `snap` into an image (software rasterizer; used for thumbnails).
pub fn render_image(visuals: &[Visual], snap: &Snapshot, w: usize, h: usize, dark: bool) -> egui::ColorImage {
    let mut v = View3D { field: Field::None, ..Default::default() };
    v.fit(visuals, snap);
    v.dist *= 0.62;
    let (r, u, f, eye) = v.basis();
    let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(w as f32, h as f32));
    let cam = Cam { eye, r, u, f, focal: rect.width().min(rect.height()) as f64 * 0.5 / (0.5f64 * 0.8).tan(), ortho: false, ortho_scale: 0.0, ortho_inv_far: 0.0, c: rect.center(), view: rect };
    let o = DrawOpts::default();
    let (sc, _) = v.build_scene(&cam, visuals, snap, snap, &o, dark);
    let bg = if dark { Color32::from_rgb(24, 26, 31) } else { Color32::from_rgb(236, 238, 242) };
    zbuffer_image(&sc, Pos2::ZERO, w, h, 1.0, bg, false).0
}

/// A line segment in pixels: ends, half width, inverse depths and color (0..255, alpha 0..1).
struct SegPx {
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
    r: f32,
    iza: f32,
    izb: f32,
    c: [f32; 4],
    id: u32,
}

/// Keeps the part of the interval [*lo, *hi] of u where lo_v ≤ k·u + c ≤ hi_v; false if none.
fn clip_linear(k: f32, c: f32, lo_v: f32, hi_v: f32, lo: &mut f32, hi: &mut f32) -> bool {
    if k.abs() < 1e-12 {
        return c >= lo_v && c <= hi_v;
    }
    let (u0, u1) = ((lo_v - c) / k, (hi_v - c) / k);
    *lo = lo.max(u0.min(u1));
    *hi = hi.min(u0.max(u1));
    true
}

/// x-interval of the row y = `py` covered by the capsule of `s` widened to radius `rr`.
fn capsule_span(s: &SegPx, py: f32, rr: f32) -> Option<(f32, f32)> {
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for (cx, cy) in [(s.ax, s.ay), (s.bx, s.by)] {
        let dy = py - cy;
        if dy.abs() <= rr {
            let dx = (rr * rr - dy * dy).sqrt();
            lo = lo.min(cx - dx);
            hi = hi.max(cx + dx);
        }
    }
    let (dx, dy) = (s.bx - s.ax, s.by - s.ay);
    let l2 = dx * dx + dy * dy;
    if l2 > 1e-6 {
        let len = l2.sqrt();
        let ry = py - s.ay;
        let (mut a, mut b) = (f32::NEG_INFINITY, f32::INFINITY);
        // along the segment: t = (u·dx + ry·dy) / l² in [0, 1]; across: (u·dy − ry·dx) / len in [−rr, rr]
        let along = clip_linear(dx / l2, ry * dy / l2, 0.0, 1.0, &mut a, &mut b);
        let across = clip_linear(dy / len, -ry * dx / len, -rr, rr, &mut a, &mut b);
        if along && across && a <= b {
            lo = lo.min(s.ax + a);
            hi = hi.max(s.ax + b);
        }
    }
    (lo <= hi).then_some((lo, hi))
}

/// Software rasterizer with a z-buffer: triangles (per-vertex colors, perspective-correct depth),
/// analytic spheres and depth-tested, antialiased line segments, in parallel row bands. `origin`
/// is the top-left corner of the view (points), `scale` pixels per point. With `pick`, also the
/// component and depth of each pixel's surface.
fn zbuffer_image(sc: &Scene, origin: Pos2, w: usize, h: usize, scale: f32, bg: Color32, pick: bool) -> (egui::ColorImage, Option<CpuPick>) {
    let (tris, spheres) = (&sc.tris, &sc.spheres);
    // view ray (x, y, 1) of a pixel, and the light in camera coordinates
    let center = sc.cam.c;
    let ortho = sc.cam.ortho;
    let ortho_scale = sc.cam.ortho_scale as f32;
    let ifocal = 1.0 / sc.cam.focal as f32;
    let light = [sc.cam.r, sc.cam.u, sc.cam.f].map(|a| dot(a, sc.light) as f32);
    const BAND: usize = 32;
    const EPS: f32 = 1e-5;
    let nb = h.div_ceil(BAND);
    let px = |p: Pos2| ((p.x - origin.x) * scale, (p.y - origin.y) * scale);
    let bin_rows = |bins: &mut Vec<Vec<u32>>, i: usize, ylo: f32, yhi: f32, xlo: f32, xhi: f32| {
        if yhi < 0.0 || ylo >= h as f32 || xhi < 0.0 || xlo >= w as f32 {
            return;
        }
        let (y0, y1) = (ylo.floor().max(0.0) as usize, (yhi.ceil().max(0.0) as usize).min(h - 1));
        for b in y0 / BAND..=y1 / BAND {
            bins[b].push(i as u32);
        }
    };
    // triangles, spheres and segments binned by row band
    let tri_px: Vec<[(f32, f32); 3]> = tris.par_iter().map(|t| t.p.map(px)).collect();
    let mut bins: Vec<Vec<u32>> = vec![vec![]; nb];
    for (i, t) in tri_px.iter().enumerate() {
        let (ylo, yhi) = (t[0].1.min(t[1].1).min(t[2].1), t[0].1.max(t[1].1).max(t[2].1));
        let (xlo, xhi) = (t[0].0.min(t[1].0).min(t[2].0), t[0].0.max(t[1].0).max(t[2].0));
        bin_rows(&mut bins, i, ylo, yhi, xlo, xhi);
    }
    let mut sbins: Vec<Vec<u32>> = vec![vec![]; nb];
    for (i, s) in spheres.iter().enumerate() {
        let (a, b) = (px(s.bounds.min), px(s.bounds.max));
        bin_rows(&mut sbins, i, a.1, b.1, a.0, b.0);
    }
    let segs: Vec<SegPx> = sc
        .segs
        .iter()
        .map(|s| {
            let (a, b) = (px(s.a), px(s.b));
            let c = [s.rgba[0] as f32, s.rgba[1] as f32, s.rgba[2] as f32, s.rgba[3] as f32 / 255.0];
            let (iza, izb) = if ortho { (s.za.max(1e-9), s.zb.max(1e-9)) } else { (1.0 / s.za.max(1e-9), 1.0 / s.zb.max(1e-9)) };
            SegPx { ax: a.0, ay: a.1, bx: b.0, by: b.1, r: (s.r * scale).max(0.5), iza, izb, c, id: s.id }
        })
        .collect();
    let mut lbins: Vec<Vec<u32>> = vec![vec![]; nb];
    for (i, s) in segs.iter().enumerate() {
        let m = s.r + 1.0;
        bin_rows(&mut lbins, i, s.ay.min(s.by) - m, s.ay.max(s.by) + m, s.ax.min(s.bx) - m, s.ax.max(s.bx) + m);
    }
    let mut pixels = vec![bg; w * h];
    let mut ids = vec![BG_ID; if pick { w * h } else { 0 }];
    let mut inv_z = vec![0f32; if pick { w * h } else { 0 }];
    // with picking off, the pick buffers are empty: one empty chunk per band keeps the zip aligned
    let id_chunks: Vec<&mut [u32]> = if pick { ids.chunks_mut(w * BAND).collect() } else { (0..nb).map(|_| Default::default()).collect() };
    let iz_chunks: Vec<&mut [f32]> = if pick { inv_z.chunks_mut(w * BAND).collect() } else { (0..nb).map(|_| Default::default()).collect() };
    pixels
        .par_chunks_mut(w * BAND)
        .zip(id_chunks)
        .zip(iz_chunks)
        .zip(bins.par_iter())
        .zip(sbins.par_iter())
        .zip(lbins.par_iter())
        .enumerate()
        .for_each(|(band, (((((rows, idc), izc), bin), sbin), lbin))| {
            let y_base = band * BAND;
            let nrows = rows.len() / w;
            let y_last = y_base + nrows - 1;
            // inverse depth (larger = nearer)
            let mut zb = vec![0f32; rows.len()];
            // component per pixel (also kept without picking: edge detection for the antialiasing)
            let mut idb = vec![BG_ID; rows.len()];
            let mut col = vec![[bg.r() as f32, bg.g() as f32, bg.b() as f32]; rows.len()];
            // opaque triangles first, translucent ones after the spheres
            let tri_pass = |translucent: bool, zb: &mut [f32], col: &mut [[f32; 3]], idb: &mut [u32]| {
                for &ti in bin {
                    let t = &tris[ti as usize];
                    if t.blend != translucent {
                        continue;
                    }
                    let p = tri_px[ti as usize];
                    let area = (p[1].0 - p[0].0) * (p[2].1 - p[0].1) - (p[1].1 - p[0].1) * (p[2].0 - p[0].0);
                    if area.abs() < 1e-12 {
                        continue;
                    }
                    let x0 = p[0].0.min(p[1].0).min(p[2].0).floor().max(0.0) as usize;
                    let x1 = (p[0].0.max(p[1].0).max(p[2].0).ceil().max(0.0) as usize).min(w - 1);
                    let ty0 = p[0].1.min(p[1].1).min(p[2].1).floor().max(y_base as f32) as usize;
                    let ty1 = (p[0].1.max(p[1].1).max(p[2].1).ceil().max(0.0) as usize).min(y_last);
                    if x0 > x1 || ty0 > ty1 {
                        continue;
                    }
                    // barycentric weights as linear functions w = a·x + b·y + c
                    let inv = 1.0 / area;
                    let edge = |pa: (f32, f32), pb: (f32, f32)| ((pa.1 - pb.1) * inv, (pb.0 - pa.0) * inv, (pa.0 * pb.1 - pa.1 * pb.0) * inv);
                    let e0 = edge(p[1], p[2]);
                    let e1 = edge(p[2], p[0]);
                    let e2 = (-e0.0 - e1.0, -e0.1 - e1.1, 1.0 - e0.2 - e1.2);
                    let iz = t.d.map(|d| 1.0 / d.max(1e-9));
                    let cs = t.colors.map(|c| {
                        let [r, g, b, _] = c.to_srgba_unmultiplied();
                        [r as f32, g as f32, b as f32]
                    });
                    let alpha = t.colors.iter().map(|c| c.a() as f32).sum::<f32>() / 765.0;
                    for y in ty0..=ty1 {
                        let py = y as f32 + 0.5;
                        // pixel centers of the row inside all three edges
                        let (mut xl, mut xr) = (x0 as f32 + 0.5, x1 as f32 + 0.5);
                        let mut empty = false;
                        let rowc = [e0, e1, e2].map(|e| e.1 * py + e.2);
                        for (e, c) in [e0, e1, e2].iter().zip(rowc) {
                            if e.0 > 1e-12 {
                                xl = xl.max((-EPS - c) / e.0);
                            } else if e.0 < -1e-12 {
                                xr = xr.min((-EPS - c) / e.0);
                            } else if c < -EPS {
                                empty = true;
                            }
                        }
                        if empty || xl > xr {
                            continue;
                        }
                        let xs = ((xl - 0.5).ceil().max(x0 as f32)) as usize;
                        let xe = ((xr - 0.5).floor().min(x1 as f32)).max(-1.0);
                        if xe < xs as f32 {
                            continue;
                        }
                        for x in xs..=xe as usize {
                            let pxx = x as f32 + 0.5;
                            let w0 = e0.0 * pxx + rowc[0];
                            let w1 = e1.0 * pxx + rowc[1];
                            let w2 = e2.0 * pxx + rowc[2];
                            if w0 < -EPS || w1 < -EPS || w2 < -EPS {
                                continue;
                            }
                            let z = if ortho {
                                1.0 / (w0 * t.d[0] + w1 * t.d[1] + w2 * t.d[2]).max(1e-6)
                            } else {
                                w0 * iz[0] + w1 * iz[1] + w2 * iz[2]
                            };
                            let k = (y - y_base) * w + x;
                            if z > zb[k] {
                                let c = [0, 1, 2].map(|j| w0 * cs[0][j] + w1 * cs[1][j] + w2 * cs[2][j]);
                                if translucent {
                                    // blended over what is behind, no depth write
                                    col[k] = [0, 1, 2].map(|j| col[k][j] * (1.0 - alpha) + c[j] * alpha);
                                } else {
                                    zb[k] = z;
                                    col[k] = c;
                                    idb[k] = t.comp;
                                }
                            }
                        }
                    }
                }
            };
            // lighting of a sphere pixel (same as shade_k, with n of length r)
            let sphere_col = |s: &Sphere, n: [f32; 3]| -> [f32; 3] {
                let d3 = |a: [f32; 3]| n[0] * a[0] + n[1] * a[1] + n[2] * a[2];
                let octant = s.axes.iter().fold(false, |odd, a| odd ^ (d3(*a) < 0.0));
                let d = (d3(light) / s.r).abs().min(1.0);
                let lum = 0.32 + 0.6 * d + 0.12 * d.powi(24);
                s.colors[octant as usize].map(|c| c * lum)
            };
            tri_pass(false, &mut zb, &mut col, &mut idb);
            for &si in sbin {
                let s = &spheres[si as usize];
                let (a, b) = (px(s.bounds.min), px(s.bounds.max));
                let x0 = a.0.floor().max(0.0) as usize;
                let x1 = (b.0.ceil().max(0.0) as usize).min(w - 1);
                let y0 = a.1.floor().max(y_base as f32) as usize;
                let y1 = (b.1.ceil().max(0.0) as usize).min(y_last);
                if x0 > x1 || y0 > y1 {
                    continue;
                }
                for y in y0..=y1 {
                    let ry = (center.y - origin.y - (y as f32 + 0.5) / scale) * ifocal;
                    for x in x0..=x1 {
                        let rx = ((x as f32 + 0.5) / scale + origin.x - center.x) * ifocal;
                        let hit = if ortho {
                            s.hit_ortho(((x as f32 + 0.5) / scale + origin.x - center.x) / ortho_scale, (center.y - origin.y - (y as f32 + 0.5) / scale) / ortho_scale)
                        } else {
                            s.hit(rx, ry)
                        };
                        let Some((depth, n)) = hit else { continue };
                        let z = 1.0 / depth;
                        let k = (y - y_base) * w + x;
                        if z <= zb[k] {
                            continue;
                        }
                        zb[k] = z;
                        col[k] = sphere_col(s, n);
                        idb[k] = s.comp;
                    }
                }
            }
            // Edge antialiasing: where the surface changes (component, depth or color jumps between
            // neighbors) the opaque triangles and spheres are sampled again at 2x2 positions inside the
            // pixel and the pixel gets the mean. Pixels elsewhere, the depth and component buffers
            // (picking), the translucent pass and the lines are untouched.
            {
                let mut slot = vec![u32::MAX; rows.len()];
                let mut n_edge = 0u32;
                let differs = |a: usize, b: usize| -> bool {
                    if idb[a] != idb[b] {
                        return true;
                    }
                    let (za, zc) = (zb[a], zb[b]);
                    if (za > 0.0) != (zc > 0.0) {
                        return true;
                    }
                    if za > 0.0 && (za - zc).abs() > 0.02 * za.max(zc) {
                        return true;
                    }
                    (0..3).map(|j| (col[a][j] - col[b][j]).abs()).sum::<f32>() > 60.0
                };
                for y in 0..nrows {
                    for x in 0..w {
                        let k = y * w + x;
                        let edge = (x + 1 < w && differs(k, k + 1)) || (x > 0 && differs(k, k - 1)) || (y + 1 < nrows && differs(k, k + w)) || (y > 0 && differs(k, k - w));
                        if edge {
                            slot[k] = n_edge;
                            n_edge += 1;
                        }
                    }
                }
                if n_edge > 0 {
                    const OFF: [(f32, f32); 4] = [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)];
                    let bgc = [bg.r() as f32, bg.g() as f32, bg.b() as f32];
                    let mut sz = vec![[0f32; 4]; n_edge as usize];
                    let mut scol = vec![[bgc; 4]; n_edge as usize];
                    for &ti in bin {
                        let t = &tris[ti as usize];
                        if t.blend {
                            continue;
                        }
                        let p = tri_px[ti as usize];
                        let area = (p[1].0 - p[0].0) * (p[2].1 - p[0].1) - (p[1].1 - p[0].1) * (p[2].0 - p[0].0);
                        if area.abs() < 1e-12 {
                            continue;
                        }
                        let x0 = p[0].0.min(p[1].0).min(p[2].0).floor().max(0.0) as usize;
                        let x1 = (p[0].0.max(p[1].0).max(p[2].0).ceil().max(0.0) as usize).min(w - 1);
                        let ty0 = p[0].1.min(p[1].1).min(p[2].1).floor().max(y_base as f32) as usize;
                        let ty1 = (p[0].1.max(p[1].1).max(p[2].1).ceil().max(0.0) as usize).min(y_last);
                        if x0 > x1 || ty0 > ty1 {
                            continue;
                        }
                        let inv = 1.0 / area;
                        let edge = |pa: (f32, f32), pb: (f32, f32)| ((pa.1 - pb.1) * inv, (pb.0 - pa.0) * inv, (pa.0 * pb.1 - pa.1 * pb.0) * inv);
                        let e0 = edge(p[1], p[2]);
                        let e1 = edge(p[2], p[0]);
                        let e2 = (-e0.0 - e1.0, -e0.1 - e1.1, 1.0 - e0.2 - e1.2);
                        let iz = t.d.map(|d| 1.0 / d.max(1e-9));
                        let cs = t.colors.map(|c| {
                            let [r, g, b, _] = c.to_srgba_unmultiplied();
                            [r as f32, g as f32, b as f32]
                        });
                        for y in ty0..=ty1 {
                            for x in x0..=x1 {
                                let sl = slot[(y - y_base) * w + x];
                                if sl == u32::MAX {
                                    continue;
                                }
                                for (si, (ox, oy)) in OFF.iter().enumerate() {
                                    let (sx, sy) = (x as f32 + ox, y as f32 + oy);
                                    let w0 = e0.0 * sx + e0.1 * sy + e0.2;
                                    let w1 = e1.0 * sx + e1.1 * sy + e1.2;
                                    let w2 = e2.0 * sx + e2.1 * sy + e2.2;
                                    if w0 < -EPS || w1 < -EPS || w2 < -EPS {
                                        continue;
                                    }
                                    let z = if ortho {
                                        1.0 / (w0 * t.d[0] + w1 * t.d[1] + w2 * t.d[2]).max(1e-6)
                                    } else {
                                        w0 * iz[0] + w1 * iz[1] + w2 * iz[2]
                                    };
                                    if z > sz[sl as usize][si] {
                                        sz[sl as usize][si] = z;
                                        scol[sl as usize][si] = [0, 1, 2].map(|j| w0 * cs[0][j] + w1 * cs[1][j] + w2 * cs[2][j]);
                                    }
                                }
                            }
                        }
                    }
                    for &si in sbin {
                        let s = &spheres[si as usize];
                        let (a, b) = (px(s.bounds.min), px(s.bounds.max));
                        let x0 = a.0.floor().max(0.0) as usize;
                        let x1 = (b.0.ceil().max(0.0) as usize).min(w - 1);
                        let y0 = a.1.floor().max(y_base as f32) as usize;
                        let y1 = (b.1.ceil().max(0.0) as usize).min(y_last);
                        if x0 > x1 || y0 > y1 {
                            continue;
                        }
                        for y in y0..=y1 {
                            for x in x0..=x1 {
                                let sl = slot[(y - y_base) * w + x];
                                if sl == u32::MAX {
                                    continue;
                                }
                                for (sj, (ox, oy)) in OFF.iter().enumerate() {
                                    let hit = if ortho {
                                        s.hit_ortho(((x as f32 + ox) / scale + origin.x - center.x) / ortho_scale, (center.y - origin.y - (y as f32 + oy) / scale) / ortho_scale)
                                    } else {
                                        let ry = (center.y - origin.y - (y as f32 + oy) / scale) * ifocal;
                                        let rx = ((x as f32 + ox) / scale + origin.x - center.x) * ifocal;
                                        s.hit(rx, ry)
                                    };
                                    let Some((depth, n)) = hit else { continue };
                                    let z = 1.0 / depth;
                                    if z > sz[sl as usize][sj] {
                                        sz[sl as usize][sj] = z;
                                        scol[sl as usize][sj] = sphere_col(s, n);
                                    }
                                }
                            }
                        }
                    }
                    for k in 0..rows.len() {
                        let sl = slot[k];
                        if sl != u32::MAX {
                            let sc4 = &scol[sl as usize];
                            col[k] = [0, 1, 2].map(|j| (sc4[0][j] + sc4[1][j] + sc4[2][j] + sc4[3][j]) * 0.25);
                        }
                    }
                }
            }
            tri_pass(true, &mut zb, &mut col, &mut idb);
            if pick {
                idc.copy_from_slice(&idb);
                izc.copy_from_slice(&zb);
            }
            // lines: depth test against the surfaces (slightly biased towards the camera), blended
            for &li in lbin {
                let s = &segs[li as usize];
                let rr = s.r + 0.5;
                let (dx, dy) = (s.bx - s.ax, s.by - s.ay);
                let l2 = dx * dx + dy * dy;
                let ya = ((s.ay.min(s.by) - rr).floor().max(y_base as f32)) as usize;
                let yb = ((s.ay.max(s.by) + rr).ceil().max(0.0) as usize).min(y_last);
                if ya > yb {
                    continue;
                }
                for y in ya..=yb {
                    let py = y as f32 + 0.5;
                    let Some((lo, hi)) = capsule_span(s, py, rr) else { continue };
                    if hi < 0.0 || lo >= w as f32 {
                        continue;
                    }
                    let xa = (lo - 0.5).floor().max(0.0) as usize;
                    let xb = ((hi - 0.5).ceil().max(0.0) as usize).min(w - 1);
                    if xa > xb {
                        continue;
                    }
                    for x in xa..=xb {
                        let pxx = x as f32 + 0.5;
                        let t = if l2 > 1e-6 { (((pxx - s.ax) * dx + (py - s.ay) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
                        let (qx, qy) = (pxx - (s.ax + t * dx), py - (s.ay + t * dy));
                        let cov = (s.r + 0.5 - (qx * qx + qy * qy).sqrt()).clamp(0.0, 1.0);
                        if cov <= 0.0 {
                            continue;
                        }
                        let iz = if ortho {
                            1.0 / (s.iza + (s.izb - s.iza) * t).max(1e-6)
                        } else {
                            s.iza + (s.izb - s.iza) * t
                        };
                        let k = (y - y_base) * w + x;
                        if iz * 1.002 >= zb[k] {
                            let a = s.c[3] * cov;
                            for j in 0..3 {
                                col[k][j] = col[k][j] * (1.0 - a) + s.c[j] * a;
                            }
                            if a > 0.99 {
                                zb[k] = zb[k].max(iz);
                            }
                            if pick && s.id != u32::MAX && cov > 0.35 && iz * 1.003 >= izc[k] {
                                idc[k] = s.id;
                                izc[k] = iz;
                            }
                        }
                    }
                }
            }
            for (o, c) in rows.iter_mut().zip(col) {
                *o = Color32::from_rgb(c[0].clamp(0.0, 255.0) as u8, c[1].clamp(0.0, 255.0) as u8, c[2].clamp(0.0, 255.0) as u8);
            }
        });
    let img = egui::ColorImage { size: [w, h], pixels, source_size: Vec2::new(w as f32, h as f32) };
    (img, pick.then_some(CpuPick { w, h, scale, origin, ids, inv_z }))
}

/// Draws part labels without overlap: each label starts next to its anchor and, if that spot is
/// taken, moves outwards to the nearest free one. A label that ended up away from its anchor gets
/// a leader line (and a dot on the part) so it can still be traced back.
fn draw_labels(painter: &egui::Painter, view: Rect, labels: Vec<(Pos2, String, Color32)>, dark: bool) {
    if labels.is_empty() {
        return;
    }
    let bg = if dark { Color32::from_rgba_unmultiplied(20, 22, 28, 190) } else { Color32::from_rgba_unmultiplied(255, 255, 255, 200) };
    let pad = 2.0;
    // lay out the left-most anchors first so the result does not flicker with the visual order
    let mut items: Vec<_> = labels.into_iter().map(|(p, t, c)| (p, painter.layout_no_wrap(t, FontId::proportional(12.0), c), c)).collect();
    items.sort_by(|a, b| a.0.x.total_cmp(&b.0.x).then(a.0.y.total_cmp(&b.0.y)));
    let bounds = view.shrink(2.0);
    let mut placed: Vec<Rect> = vec![];
    let mut out = vec![];
    for (anchor, galley, col) in items {
        let size = galley.size() + Vec2::splat(2.0 * pad);
        // candidate top-left corners: the default spot (up-right of the anchor), then rings of growing radius
        let try_at = |tl: Pos2| -> Option<Rect> {
            let r = Rect::from_min_size(tl, size);
            (bounds.contains_rect(r) && !placed.iter().any(|q| q.intersects(r.expand(1.0)))).then_some(r)
        };
        let base = anchor + Vec2::new(6.0, -6.0 - size.y);
        let mut spot = try_at(base);
        let mut ring = 1;
        while spot.is_none() && ring <= 40 {
            let rad = 10.0 + 12.0 * ring as f32;
            let n = 8 + 4 * ring;
            for k in 0..n {
                let a = -std::f32::consts::FRAC_PI_4 + std::f32::consts::TAU * k as f32 / n as f32;
                // label center on the ring around the anchor
                let c = anchor + Vec2::new(a.cos() * (rad + size.x * 0.5), a.sin() * (rad * 0.6 + size.y * 0.5));
                if let Some(r) = try_at(c - size * 0.5) {
                    spot = Some(r);
                    break;
                }
            }
            ring += 1;
        }
        // nothing free (crowded view): keep the default spot
        let r = spot.unwrap_or_else(|| Rect::from_min_size(base, size));
        placed.push(r);
        out.push((anchor, r, galley, col));
    }
    for (anchor, r, galley, col) in out {
        // the point of the label rectangle closest to the anchor
        let near = Pos2::new(anchor.x.clamp(r.left(), r.right()), anchor.y.clamp(r.top(), r.bottom()));
        if near.distance(anchor) > 8.0 {
            let lc = col.gamma_multiply(0.75);
            painter.line_segment([anchor, near], Stroke::new(1.0, lc));
            painter.circle_filled(anchor, 2.0, lc);
        }
        painter.rect_filled(r, 3.0, bg);
        painter.galley(r.min + Vec2::splat(pad), galley, col);
    }
}
