//! Software 3D viewer (egui painter): rigid bodies, FE meshes (beams, shells, solids),
//! joints and boundary-condition markers, colored by displacement, temperature, von Mises
//! stress or scalar field, with orbit / pan / zoom, highlighting and surface picking.

use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, Vec2};
use omp::assemble::{Anchor, LinkStyle, NodeSrc, Visual, qrot};
use omp::run::Snapshot;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Field {
    None,
    Displacement,
    Temperature,
    Stress,
    Scalar,
}

pub struct View3D {
    pub yaw: f64,
    pub pitch: f64,
    pub dist: f64,
    pub target: [f64; 3],
    pub field: Field,
    pub show_names: bool,
    pub fitted: bool,
    /// keep the camera centered on the model (vehicles, long travels)
    pub follow: bool,
    /// component the camera follows (None: the whole model); used while `follow` is on
    pub track: Option<u32>,
    /// color map of field coloring (None: the default blue–red map)
    pub cmap: Option<wbm::render::Colormap>,
    /// z-buffered rendering of the scene
    pub tex: Option<egui::TextureHandle>,
    /// draw floors and vehicle terrains
    pub show_ground: bool,
    /// draw an axis arrow at each joint
    pub show_axes: bool,
    /// smoothed corner normals of rigid surface meshes (local frame), by mesh address
    pub normals_cache: std::cell::RefCell<std::collections::HashMap<usize, std::sync::Arc<Vec<[[f64; 3]; 3]>>>>,
}

impl Default for View3D {
    fn default() -> Self {
        View3D { yaw: -0.9, pitch: 0.45, dist: 3.0, target: [0.0; 3], field: Field::Displacement, show_names: false, fitted: false, follow: false, track: None, cmap: None, tex: None, show_ground: true, show_axes: false, normals_cache: Default::default() }
    }
}

/// What happened in the viewport during this frame.
#[derive(Default, Clone, Debug)]
pub struct ViewEvents {
    /// component under the cursor when clicked
    pub clicked: Option<u32>,
    pub clicked_empty: bool,
    /// world point under the cursor (on a drawn surface) and whether the primary button is down
    pub hover_point: Option<[f64; 3]>,
    pub dragging_primary: bool,
    pub hovered: bool,
}

struct Cam {
    eye: [f64; 3],
    r: [f64; 3],
    u: [f64; 3],
    f: [f64; 3],
    focal: f64,
    c: Pos2,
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
        Some((Pos2::new((self.c.x as f64 + x / z * self.focal) as f32, (self.c.y as f64 - y / z * self.focal) as f32), z))
    }
}

/// Blue → cyan → green → yellow → red colormap, t in [0, 1].
pub fn colormap(t: f32) -> Color32 {
    let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 };
    let stops: [(f32, [f32; 3]); 5] = [(0.0, [0.19, 0.25, 0.75]), (0.25, [0.15, 0.65, 0.85]), (0.5, [0.35, 0.80, 0.35]), (0.75, [0.95, 0.80, 0.20]), (1.0, [0.85, 0.20, 0.15])];
    for w in stops.windows(2) {
        if t <= w[1].0 {
            let s = (t - w[0].0) / (w[1].0 - w[0].0);
            let c: Vec<u8> = (0..3).map(|i| ((w[0].1[i] + s * (w[1].1[i] - w[0].1[i])) * 255.0) as u8).collect();
            return Color32::from_rgb(c[0], c[1], c[2]);
        }
    }
    Color32::from_rgb(217, 51, 38)
}

struct Tri {
    p: [Pos2; 3],
    w: [[f64; 3]; 3],
    /// per-vertex camera depth (z-buffer)
    d: [f64; 3],
    /// per-vertex colors (interpolated across the triangle)
    colors: [Color32; 3],
    comp: u32,
}

fn shade_k(n: [f64; 3], light: [f64; 3]) -> f64 {
    let n = norm(n);
    let d = dot(n, light).abs();
    // diffuse + a little specular highlight
    0.32 + 0.6 * d + 0.12 * d.powi(24)
}

fn mul(c: Color32, k: f64) -> Color32 {
    let f = |x: u8| ((x as f64) * k).clamp(0.0, 255.0) as u8;
    Color32::from_rgba_unmultiplied(f(c.r()), f(c.g()), f(c.b()), c.a())
}

/// Per-corner normals of a triangle mesh, smoothed across edges whose dihedral angle is
/// below ~40° (sharp feature edges stay crisp).
pub fn corner_normals(pos: &[[f64; 3]], tris: &[[u32; 3]]) -> Vec<[[f64; 3]; 3]> {
    let fnorm: Vec<[f64; 3]> = tris.iter().map(|t| cross(sub(pos[t[1] as usize], pos[t[0] as usize]), sub(pos[t[2] as usize], pos[t[0] as usize]))).collect();
    let mut adj: Vec<Vec<u32>> = vec![vec![]; pos.len()];
    for (i, t) in tris.iter().enumerate() {
        for k in t {
            if let Some(a) = adj.get_mut(*k as usize) {
                a.push(i as u32);
            }
        }
    }
    tris.iter()
        .enumerate()
        .map(|(i, t)| {
            let ni = norm(fnorm[i]);
            t.map(|k| {
                let mut acc = [0.0; 3];
                for j in adj.get(k as usize).map(|v| v.as_slice()).unwrap_or(&[]) {
                    let fj = fnorm[*j as usize];
                    let nj = norm(fj);
                    if dot(ni, nj) > 0.76 {
                        acc = add(acc, fj);
                    }
                }
                if dot(acc, acc) > 0.0 { norm(acc) } else { ni }
            })
        })
        .collect()
}

struct Drawn<'a> {
    sc: Scene<'a>,
    legend: Option<(&'static str, f32, f32)>,
    anchors: std::collections::HashMap<u32, Pos2>,
}

struct Scene<'a> {
    cam: &'a Cam,
    tris: Vec<Tri>,
    /// polylines: points, stroke, mean depth, per-point depths (empty: overlay, no depth test)
    lines: Vec<(Vec<Pos2>, Stroke, f64, Vec<f64>)>,
    labels: Vec<(Pos2, String, Color32)>,
    light: [f64; 3],
    comp: u32,
}

impl<'a> Scene<'a> {
    fn shade(&self, c: Color32, n: [f64; 3]) -> Color32 {
        mul(c, shade_k(n, self.light))
    }
    fn tri(&mut self, a: [f64; 3], b: [f64; 3], c: [f64; 3], col: Color32, shaded: bool) {
        let color = if shaded { self.shade(col, cross(sub(b, a), sub(c, a))) } else { col };
        self.push_clipped([a, b, c], [color; 3]);
    }
    /// smooth-shaded triangle: per-vertex normals and colors
    fn tri_smooth(&mut self, v: [[f64; 3]; 3], n: [[f64; 3]; 3], cols: [Color32; 3]) {
        let colors = [0, 1, 2].map(|i| mul(cols[i], shade_k(n[i], self.light)));
        self.push_clipped(v, colors);
    }
    /// Projects a triangle (colors already shaded) into the scene, clipped against the near plane:
    /// a large triangle (the floor) that reaches behind the camera keeps its visible part instead of
    /// being dropped whole.
    fn push_clipped(&mut self, v: [[f64; 3]; 3], colors: [Color32; 3]) {
        const NEAR: f64 = 0.02;
        let z = v.map(|p| dot(sub(p, self.cam.eye), self.cam.f));
        if z.iter().all(|z| *z >= NEAR) {
            if let (Some(pa), Some(pb), Some(pc)) = (self.cam.p(v[0]), self.cam.p(v[1]), self.cam.p(v[2])) {
                self.tris.push(Tri { p: [pa.0, pb.0, pc.0], w: v, d: [pa.1, pb.1, pc.1], colors, comp: self.comp });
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
                self.tris.push(Tri { p: [pa.0, pb.0, pc.0], w: [a.0, b.0, c.0], d: [pa.1, pb.1, pc.1], colors: [a.1, b.1, c.1], comp: self.comp });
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
    fn line(&mut self, pts: &[[f64; 3]], stroke: Stroke) {
        let mut ds = vec![];
        let p: Vec<Pos2> = pts
            .iter()
            .filter_map(|w| {
                self.cam.p(*w).map(|x| {
                    ds.push(x.1);
                    x.0
                })
            })
            .collect();
        if p.len() >= 2 {
            let d = ds.iter().sum::<f64>() / ds.len() as f64;
            self.lines.push((p, stroke, d, ds));
        }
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
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut addp = |p: [f64; 3], r: f64| {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k] - r);
            hi[k] = hi[k].max(p[k] + r);
        }
    };
    for v in visuals {
        match v {
            Visual::Body { id, dims, shape, .. } => {
                if let Some(b) = snap.bodies.get(*id as usize) {
                    let r = if *shape == 0 || *shape == 3 { dims[0].max(dims[1]).max(dims[2]) * 0.6 } else { dims[0].max(dims[1]) * 0.6 };
                    addp([b[0], b[1], b[2]], r);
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
            Visual::Particles { cloud, radius, .. } => {
                for q in snap.particles.get(*cloud).map(|v| v.as_slice()).unwrap_or(&[]) {
                    addp([q[0] as f64, q[1] as f64, q[2] as f64], *radius);
                }
            }
            _ => {}
        }
    }
    if !lo[0].is_finite() {
        return ([-1.0; 3], [1.0; 3]);
    }
    (lo, hi)
}

fn inside(p: Pos2, t: &[Pos2; 3]) -> Option<[f32; 3]> {
    let d = (t[1].y - t[2].y) * (t[0].x - t[2].x) + (t[2].x - t[1].x) * (t[0].y - t[2].y);
    if d.abs() < 1e-9 {
        return None;
    }
    let a = ((t[1].y - t[2].y) * (p.x - t[2].x) + (t[2].x - t[1].x) * (p.y - t[2].y)) / d;
    let b = ((t[2].y - t[0].y) * (p.x - t[2].x) + (t[0].x - t[2].x) * (p.y - t[2].y)) / d;
    let c = 1.0 - a - b;
    if a >= 0.0 && b >= 0.0 && c >= 0.0 { Some([a, b, c]) } else { None }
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
    /// colors (fully transparent = not drawn) and whether to shade them
    pub surfaces: Vec<(Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<Color32>, bool)>,
    /// 3D line segments (outlines)
    pub lines3d: Vec<([f64; 3], [f64; 3], Color32)>,
    /// mesh coloring by caller-supplied values (replaces the `field` coloring of meshes)
    pub values: Option<&'a NodeValues>,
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

impl View3D {
    /// Camera mode menu: fixed, following the whole model, or following one part.
    pub fn follow_menu(&mut self, ui: &mut egui::Ui, salt: &str, visuals: &[Visual]) {
        let mut parts: Vec<(u32, String)> = vec![];
        for v in visuals {
            let (comp, name) = match v {
                Visual::Body { comp, name, .. } | Visual::Mesh { comp, name, .. } | Visual::Particles { comp, name, .. } => (*comp, name),
                _ => continue,
            };
            if !name.is_empty() && !parts.iter().any(|p| p.0 == comp) {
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
        self.dist = dot(sub(hi, lo), sub(hi, lo)).sqrt().max(0.2) * 1.6;
        self.fitted = true;
    }

    pub fn fit(&mut self, visuals: &[Visual], snap: &Snapshot) {
        let (lo, hi) = bbox(visuals, snap);
        self.target = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
        let d = dot(sub(hi, lo), sub(hi, lo)).sqrt().max(0.2);
        self.dist = d * 1.6;
        self.fitted = true;
    }

    /// Draws `snap`.
    /// Builds the projected scene (triangles with per-vertex colors, lines, labels).
    fn build_scene<'c>(&self, cam: &'c Cam, visuals: &[Visual], snap: &Snapshot, reference: &Snapshot, o: &DrawOpts, dark: bool) -> Drawn<'c> {
        let (r, u, f) = (cam.r, cam.u, cam.f);
        let light = norm(add(scale(f, -1.0), add(scale(u, 0.6), scale(r, -0.4))));
        let mut sc = Scene { cam, tris: vec![], lines: vec![], labels: vec![], light, comp: u32::MAX };
        let tc = if dark { Color32::WHITE } else { Color32::BLACK };

        // ground grid
        let (lo, hi) = bbox(visuals, reference);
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
        let (flo, fhi) = snap.field.iter().cloned().fold((f32::INFINITY, f32::NEG_INFINITY), |a, v| (a.0.min(v), a.1.max(v)));
        let field = self.field;
        let mut legend: Option<(&str, f32, f32)> = None;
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
        let hl = |c: u32| o.highlight.contains(&c);
        let hl_col = Color32::from_rgb(255, 210, 60);
        let fixed_col = |c: u32| o.comp_colors.iter().find(|x| x.0 == c).map(|x| x.1);
        // screen anchor of each component (for value tags)
        let mut anchors: std::collections::HashMap<u32, Pos2> = Default::default();

        for v in visuals {
            match v {
                Visual::Body { id, comp, shape, dims, offset, color, name, surf } => {
                    let Some(b) = snap.bodies.get(*id as usize) else { continue };
                    sc.comp = *comp;
                    let q = [b[3], b[4], b[5], b[6]];
                    let x = [b[0], b[1], b[2]];
                    let w = |l: [f64; 3]| add(x, qrot(q, add(l, *offset)));
                    let mut col = fixed_col(*comp).unwrap_or(Color32::from_rgb(color[0], color[1], color[2]));
                    if hl(*comp) {
                        col = hl_col;
                    }
                    if let Some(p) = cam.p(add(x, qrot(q, *offset))) {
                        anchors.entry(*comp).or_insert(p.0);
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
                        1 | 3 | 5 => {
                            let s = if *shape == 3 { *dims } else { [dims[0].max(1e-9); 3] };
                            let (nu, nv) = (40, 20);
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
                            let ns = 48;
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
                            if let Some(s) = surf {
                                let pos: Vec<[f64; 3]> = s.verts.iter().map(|p| w([p[0] as f64, p[1] as f64, p[2] as f64])).collect();
                                let cn = self.surf_normals(s, &pos);
                                for (t, n) in s.tris.iter().zip(cn.iter()) {
                                    sc.tri_smooth(t.map(|k| pos[k as usize]), *n, [col; 3]);
                                }
                            }
                        }
                    }
                    if self.show_names && !name.is_empty()
                        && let Some(p) = cam.p(x) {
                            sc.labels.push((p.0, name.clone(), tc));
                        }
                }
                Visual::Floor { .. } | Visual::Terrain { .. } if !self.show_ground => {}
                Visual::Terrain { comp, dynamic: Some(k), x0, y0, dx, nx, ny, base, .. } => {
                    // deformable soil: the stored tiles, cells inside the patch; runs of undisturbed cells
                    // of a row are drawn as one quad
                    sc.comp = *comp;
                    let Some(tiles) = snap.soil.get(*k) else { continue };
                    let n = omp::run::TERRAIN_TILE;
                    let ts = dx * n as f64;
                    let (xe, ye) = (x0 + dx * (*nx as f64 - 1.0), y0 + dx * (*ny as f64 - 1.0));
                    let col = |h: f64| -> Color32 {
                        // sand, darker where the soil sank
                        let s = ((*base - h) / 0.12).clamp(0.0, 1.0) as f32;
                        Color32::from_rgb((196.0 - 90.0 * s) as u8, (172.0 - 90.0 * s) as u8, (124.0 - 70.0 * s) as u8)
                    };
                    let flat_col = col(*base);
                    for t in tiles {
                        if t.h.len() < (n + 1) * (n + 1) {
                            continue;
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
                    }
                }
                Visual::Terrain { comp, x0, y0, dx, dy, nx, ny, heights, .. } => {
                    sc.comp = *comp;
                    let hs = heights.as_slice();
                    if hs.len() < nx * ny || *nx < 2 || *ny < 2 {
                        continue;
                    }
                    let rigid = if dark { Color32::from_rgb(70, 76, 70) } else { Color32::from_rgb(178, 184, 172) };
                    // tiles of deformable soil of this frame: a flat patch leaves them out (the soil there
                    // may sink below the patch); the rows of tiles are covered with runs of quads between them
                    let soil: Option<(f64, std::collections::HashSet<(i32, i32)>)> = visuals.iter().find_map(|v| match v {
                        Visual::Terrain { dynamic: Some(k), dx, .. } => snap.soil.get(*k).map(|t| (dx * omp::run::TERRAIN_TILE as f64, t.iter().map(|t| (t.i, t.j)).collect())),
                        _ => None,
                    });
                    if let Some((ts, holes)) = soil.filter(|s| !s.1.is_empty() && *nx == 2 && *ny == 2) {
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
                        continue;
                    }
                    let (nx, ny) = (*nx, *ny);
                    let pt = |i: usize, j: usize| [x0 + i as f64 * dx, y0 + j as f64 * dy, hs[j * nx + i] as f64];
                    for j in 0..ny - 1 {
                        for i in 0..nx - 1 {
                            let (a, b, c, d) = (pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1));
                            sc.tri(a, b, c, rigid, true);
                            sc.tri(a, c, d, rigid, true);
                        }
                    }
                }
                Visual::Floor { height, size } => {
                    let s = *size;
                    sc.comp = u32::MAX;
                    let c = if dark { Color32::from_rgb(60, 64, 72) } else { Color32::from_rgb(190, 194, 200) };
                    sc.quad([-s, -s, *height], [s, -s, *height], [s, s, *height], [-s, s, *height], c);
                }
                Visual::Mesh { comp, src, nodes, tris, tri_elem, lines, color, name, stress, scalar } => {
                    sc.comp = *comp;
                    let fc = fixed_col(*comp);
                    let base = if hl(*comp) { hl_col } else { fc.unwrap_or(Color32::from_rgb(color[0], color[1], color[2])) };
                    if !nodes.is_empty()
                        && let Some(p) = cam.p(mesh_node(snap, *src, nodes, (nodes.len() / 2) as u32)) {
                            anchors.entry(*comp).or_insert(p.0);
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
                    let has_t = matches!(src, NodeSrc::Mp(_)) && snap.mp.iter().flatten().any(|p| p[3] != 0.0);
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
                            return ext_val(k).map(|v| cm(ext_t(v))).unwrap_or(base);
                        }
                        match field {
                            Field::Displacement => cm(disp(k) / dmax),
                            Field::Temperature if has_t => cm((temp(k).unwrap_or(o.t_range.0) - o.t_range.0) / (o.t_range.1 - o.t_range.0).max(1e-9)),
                            Field::Scalar if *scalar && fhi > flo => cm((temp(k).unwrap_or(flo) - flo) / (fhi - flo)),
                            _ => base,
                        }
                    };
                    let pos: Vec<[f64; 3]> = (0..nodes.len() as u32).map(|k| mesh_node(snap, *src, nodes, k)).collect();
                    let cn = corner_normals(&pos, tris);
                    // element stresses averaged to the nodes for smooth contours
                    let ext_elem = o.values.and_then(|nv| stress.and_then(|si| nv.elem.get(si)));
                    let node_stress: Option<Vec<f32>> = match (field, stress) {
                        _ if o.values.is_some() && ext_elem.is_none() => None,
                        (_, Some(si)) if fc.is_none() && (field == Field::Stress || ext_elem.is_some()) => ext_elem.or(snap.stress.get(*si)).map(|es| {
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
                        }),
                        _ => None,
                    };
                    for (ti, t) in tris.iter().enumerate() {
                        let vw = t.map(|k| pos[k as usize]);
                        let cols = match &node_stress {
                            Some(ns) if ext_elem.is_some() => t.map(|k| ns.get(k as usize).copied().filter(|v| v.is_finite()).map(|v| cm(ext_t(v))).unwrap_or(base)),
                            Some(ns) => t.map(|k| cm(ns.get(k as usize).copied().unwrap_or(0.0) / smax)),
                            None => t.map(vcol),
                        };
                        sc.tri_smooth(vw, cn[ti], cols);
                    }
                    let lw = if tris.is_empty() { 4.0 } else { 1.0 };
                    for l in lines.iter() {
                        let a = mesh_node(snap, *src, nodes, l[0]);
                        let bb = mesh_node(snap, *src, nodes, l[1]);
                        let c = if !tris.is_empty() {
                            Color32::from_black_alpha(90)
                        } else if o.values.is_some() {
                            vcol(l[0])
                        } else if field == Field::Displacement {
                            cm(disp(l[0]).max(disp(l[1])) / dmax)
                        } else {
                            base
                        };
                        sc.line(&[a, bb], Stroke::new(lw, c));
                    }
                    match field {
                        _ if o.values.is_some() => {}
                        Field::Displacement => {
                            legend.get_or_insert(("|u| [m]", 0.0, dmax));
                        }
                        Field::Stress if stress.is_some() => legend = Some(("σ_vM [Pa]", 0.0, smax)),
                        Field::Temperature if has_t => legend = Some(("T [K]", o.t_range.0, o.t_range.1)),
                        Field::Scalar if *scalar && fhi > flo => legend = Some(("\u{1}field", flo, fhi)),
                        _ => {}
                    }
                    if self.show_names && !nodes.is_empty()
                        && let Some(p) = cam.p(mesh_node(snap, *src, nodes, (nodes.len() / 2) as u32)) {
                            sc.labels.push((p.0, name.clone(), tc));
                        }
                }
                Visual::Link { a, b, style, comp } => {
                    let pa = anchor_world(a, snap);
                    let pb = anchor_world(b, snap);
                    if let Some(s) = cam.p(add(pa, scale(sub(pb, pa), 0.5))) {
                        anchors.entry(*comp).or_insert(s.0);
                    }
                    let hc = hl(*comp);
                    match style {
                        LinkStyle::Rod => sc.line(&[pa, pb], Stroke::new(3.0, if hc { hl_col } else { Color32::from_rgb(200, 200, 200) })),
                        LinkStyle::Actuator => {
                            let m = add(pa, scale(sub(pb, pa), 0.55));
                            sc.line(&[pa, m], Stroke::new(8.0, if hc { hl_col } else { Color32::from_rgb(90, 110, 160) }));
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
                            sc.line(&pts, Stroke::new(2.0, if hc { hl_col } else { Color32::from_rgb(240, 190, 80) }));
                        }
                    }
                }
                Visual::Joint { at, axis, comp, name } => {
                    let p = anchor_world(at, snap);
                    let hc = hl(*comp);
                    if let Some(s) = cam.p(p) {
                        anchors.entry(*comp).or_insert(s.0);
                        let sz = if hc { 13.0 } else { 9.0 };
                        sc.lines.push((vec![s.0, s.0 + Vec2::new(0.1, 0.0)], Stroke::new(sz, Color32::from_rgb(230, 230, 230)), 0.0, vec![]));
                        sc.lines.push((vec![s.0, s.0 + Vec2::new(0.1, 0.0)], Stroke::new(sz - 4.0, if hc { hl_col } else { Color32::from_rgb(220, 60, 60) }), 0.0, vec![]));
                        if self.show_axes || hc {
                            // axis arrow (body rotation applied for body anchors)
                            let ax = if at.body >= 0 {
                                snap.bodies.get(at.body as usize).zip(reference.bodies.get(at.body as usize)).map(|(b, b0)| {
                                    let q0 = [b0[3], -b0[4], -b0[5], -b0[6]];
                                    qrot([b[3], b[4], b[5], b[6]], qrot(q0, *axis))
                                }).unwrap_or(*axis)
                            } else {
                                *axis
                            };
                            let len = ext * 0.08;
                            sc.line(&[p, add(p, scale(norm(ax), len))], Stroke::new(if hc { 3.0 } else { 2.0 }, if hc { hl_col } else { Color32::from_rgb(240, 120, 120) }));
                        }
                        if self.show_names || hc {
                            sc.labels.push((s.0, name.clone(), if hc { hl_col } else { tc }));
                        }
                    }
                }
                Visual::Particles { comp, cloud, radius, color, name } => {
                    sc.comp = *comp;
                    let col = if hl(*comp) { hl_col } else { Color32::from_rgb(color[0], color[1], color[2]) };
                    // each particle as a small screen-facing octahedron (shaded)
                    for q in snap.particles.get(*cloud).map(|v| v.as_slice()).unwrap_or(&[]) {
                        let c = [q[0] as f64, q[1] as f64, q[2] as f64];
                        let r = *radius;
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
                    }
                    if self.show_names
                        && let Some(q) = snap.particles.get(*cloud).and_then(|v| v.first())
                            && let Some(p) = cam.p([q[0] as f64, q[1] as f64, q[2] as f64]) {
                                sc.labels.push((p.0, name.clone(), tc));
                            }
                }
                Visual::Marker { at, comp, name, kind } => {
                    let p = anchor_world(at, snap);
                    let hc = hl(*comp);
                    if let Some(s) = cam.p(p) {
                        anchors.entry(*comp).or_insert(s.0);
                        sc.labels.push((s.0, kind.to_string(), if hc { hl_col } else { Color32::from_rgb(120, 200, 255) }));
                        if hc || self.show_names {
                            sc.labels.push((s.0, name.clone(), if hc { hl_col } else { tc }));
                        }
                    }
                }
            }
        }

        sc.comp = u32::MAX;
        for (verts, tris, cols, shade) in &o.surfaces {
            for t in tris {
                let c = t.map(|k| cols.get(k as usize).copied().unwrap_or(Color32::TRANSPARENT));
                if c.iter().any(|x| x.a() == 0) {
                    continue;
                }
                let v = t.map(|k| verts[k as usize]);
                if *shade {
                    let n = cross(sub(v[1], v[0]), sub(v[2], v[0]));
                    sc.tri_smooth(v, [n; 3], c);
                } else {
                    let (Some(pa), Some(pb), Some(pc)) = (cam.p(v[0]), cam.p(v[1]), cam.p(v[2])) else { continue };
                    sc.tris.push(Tri { p: [pa.0, pb.0, pc.0], w: v, d: [pa.1, pb.1, pc.1], colors: c, comp: u32::MAX });
                }
            }
        }
        for (a, b, c) in &o.lines3d {
            sc.line(&[*a, *b], Stroke::new(1.5, *c));
        }
        Drawn { sc, legend, anchors }
    }

    pub fn show(&mut self, ui: &mut egui::Ui, visuals: &[Visual], snap: &Snapshot, o: &DrawOpts) -> ViewEvents {
        let reference = o.reference.unwrap_or(snap);
        if !self.fitted {
            self.fit(visuals, reference);
        }
        if self.follow {
            let part: Vec<Visual> = match self.track {
                Some(c) => visuals
                    .iter()
                    .filter(|v| matches!(v, Visual::Body { comp, .. } | Visual::Mesh { comp, .. } | Visual::Particles { comp, .. } if *comp == c))
                    .cloned()
                    .collect(),
                None => vec![],
            };
            let (lo, hi) = if part.is_empty() { bbox(visuals, snap) } else { bbox(&part, snap) };
            self.target = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
        }
        let mut ev = ViewEvents::default();
        let avail = ui.available_size().max(Vec2::new(100.0, 100.0));
        let (resp, painter) = ui.allocate_painter(avail, Sense::click_and_drag());
        let rect = resp.rect;
        let dark = ui.visuals().dark_mode;
        painter.rect_filled(rect, 0.0, if dark { Color32::from_rgb(24, 26, 31) } else { Color32::from_rgb(236, 238, 242) });
        let shift = ui.input(|i| i.modifiers.shift);
        let orbit_btn = if o.paint_mode { egui::PointerButton::Secondary } else { egui::PointerButton::Primary };
        if resp.dragged_by(orbit_btn) && !shift {
            let d = resp.drag_delta();
            self.yaw -= d.x as f64 * 0.008;
            self.pitch = (self.pitch + d.y as f64 * 0.008).clamp(-1.5, 1.5);
        }
        let (r, u, f, eye) = self.basis();
        let pan = resp.dragged_by(egui::PointerButton::Middle) || (resp.dragged_by(orbit_btn) && shift) || (!o.paint_mode && resp.dragged_by(egui::PointerButton::Secondary));
        if pan {
            let d = resp.drag_delta();
            let k = self.dist * 0.0015;
            self.target = add(self.target, add(scale(r, -d.x as f64 * k), scale(u, d.y as f64 * k)));
        }
        ev.hovered = resp.hovered();
        if resp.hovered() {
            let s = ui.input(|i| i.smooth_scroll_delta.y + (i.zoom_delta() - 1.0) * 200.0);
            if s != 0.0 {
                self.dist *= (-(s as f64) * 0.002).exp();
            }
        }
        if resp.double_clicked() {
            self.fit(visuals, snap);
        }
        let cam = Cam { eye, r, u, f, focal: rect.width().min(rect.height()) as f64 * 0.5 / (0.5f64 * 0.8).tan(), c: rect.center() };
        let tc = if dark { Color32::WHITE } else { Color32::BLACK };
        let painter = painter.with_clip_rect(rect);
        let Drawn { sc, legend, anchors } = self.build_scene(&cam, visuals, snap, reference, o, dark);
        // picking
        let pointer = resp.hover_pos();
        if let Some(pp) = pointer {
            // the nearest surface under the cursor (interpolated depth)
            let hit = sc
                .tris
                .iter()
                .filter_map(|t| inside(pp, &t.p).map(|bc| (t, bc, 1.0 / (bc[0] as f64 / t.d[0] + bc[1] as f64 / t.d[1] + bc[2] as f64 / t.d[2]))))
                .min_by(|a, b| a.2.partial_cmp(&b.2).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(t, bc, _)| (t, bc));
            if let Some((t, bc)) = hit {
                let w = [0, 1, 2].iter().fold([0.0; 3], |acc, k| add(acc, scale(t.w[*k], bc[*k] as f64)));
                ev.hover_point = Some(w);
                if resp.clicked() {
                    if t.comp != u32::MAX {
                        ev.clicked = Some(t.comp);
                    } else {
                        ev.clicked_empty = true;
                    }
                }
            } else if resp.clicked() {
                ev.clicked_empty = true;
            }
        }
        ev.dragging_primary = resp.is_pointer_button_down_on() && ui.input(|i| i.pointer.primary_down());

        // z-buffered rasterization of surfaces and lines (exact occlusion), shown as a texture
        let ppp = ui.ctx().pixels_per_point();
        let scale = ppp.min((4.0e6 / (rect.width() * rect.height()).max(1.0)).sqrt()).max(0.5);
        let (wpx, hpx) = ((rect.width() * scale).round().max(1.0) as usize, (rect.height() * scale).round().max(1.0) as usize);
        let bg = if dark { Color32::from_rgb(24, 26, 31) } else { Color32::from_rgb(236, 238, 242) };
        let img = zbuffer_image(&sc.tris, &sc.lines, rect.min, wpx, hpx, scale, bg);
        match &mut self.tex {
            Some(t) => t.set(img, egui::TextureOptions::LINEAR),
            None => self.tex = Some(ui.ctx().load_texture("view3d", img, egui::TextureOptions::LINEAR)),
        }
        if let Some(t) = &self.tex {
            painter.image(t.id(), rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        }
        // overlay markers (no depth)
        for (pts, s, _, ds) in sc.lines {
            if ds.is_empty() {
                painter.add(Shape::line(pts, s));
            }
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
        draw_labels(&painter, rect, sc.labels, dark);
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
        if let Some((lab, lo, hi)) = &o.legend {
            draw_legend(&painter, rect, lab, *lo, *hi, tc, &cm);
        } else if let Some((lab, lo, hi)) = legend {
            // the scalar field's legend carries the field's own name
            let lab = if lab == "\u{1}field" { if o.field_label.is_empty() { "field" } else { o.field_label.as_str() } } else { lab };
            draw_legend(&painter, rect, lab, lo, hi, tc, &cm);
        }
        // value tags: stacked boxes at the component, the rest listed in the corner
        let mut stack: std::collections::HashMap<u32, f32> = Default::default();
        let mut corner_y = rect.top() + 30.0;
        let bg = if dark { Color32::from_rgba_unmultiplied(20, 22, 28, 210) } else { Color32::from_rgba_unmultiplied(255, 255, 255, 220) };
        for (c, t, col) in &o.tags {
            let at = c.and_then(|c| anchors.get(&c).copied().map(|p| (c, p)));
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
            painter.rect_filled(r, 3.0, bg);
            painter.rect_stroke(r, 3.0, Stroke::new(1.0, col.gamma_multiply(0.7)), egui::StrokeKind::Inside);
            painter.galley(pos, galley, *col);
        }
        let hint = o.hint.clone().unwrap_or_else(|| "drag: orbit · shift/right-drag: pan · scroll: zoom · double-click: fit".into());
        painter.text(rect.left_bottom() + Vec2::new(10.0, -8.0), Align2::LEFT_BOTTOM, hint, FontId::proportional(11.0), Color32::GRAY);
        ev
    }

    /// Corner normals of a rigid surface, computed once in the local frame and rotated with the body.
    fn surf_normals(&self, s: &std::sync::Arc<omp::assemble::TriSurf>, world: &[[f64; 3]]) -> Vec<[[f64; 3]; 3]> {
        let key = std::sync::Arc::as_ptr(s) as usize;
        let local = self
            .normals_cache
            .borrow_mut()
            .entry(key)
            .or_insert_with(|| {
                let p: Vec<[f64; 3]> = s.verts.iter().map(|v| [v[0] as f64, v[1] as f64, v[2] as f64]).collect();
                std::sync::Arc::new(corner_normals(&p, &s.tris))
            })
            .clone();
        // rotation of the body: from three surface points (rigid transform of local → world)
        if s.verts.len() < 3 || world.len() != s.verts.len() {
            return local.to_vec();
        }
        let rot = rigid_rotation(&s.verts, world);
        local.iter().map(|c| c.map(|n| mat_vec(&rot, n))).collect()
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
    let f = |v: f32| if v.abs() >= 1e4 || (v != 0.0 && v.abs() < 1e-2) { format!("{v:.2e}") } else { format!("{v:.3}") };
    painter.text(bar.left_top() + Vec2::new(-4.0, 0.0), Align2::RIGHT_CENTER, f(hi), FontId::proportional(11.0), tc);
    painter.text(bar.left_bottom() + Vec2::new(-4.0, 0.0), Align2::RIGHT_CENTER, f(lo), FontId::proportional(11.0), tc);
    painter.text(bar.center_top() + Vec2::new(0.0, -6.0), Align2::CENTER_BOTTOM, label, FontId::proportional(11.0), tc);
}

fn mat_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [dot(m[0], v), dot(m[1], v), dot(m[2], v)]
}

/// Rotation matrix of the rigid transform mapping `local` vertices onto `world` (built from
/// two non-parallel edges of the point set).
fn rigid_rotation(local: &[[f32; 3]], world: &[[f64; 3]]) -> [[f64; 3]; 3] {
    let l = |i: usize| [local[i][0] as f64, local[i][1] as f64, local[i][2] as f64];
    let n = local.len();
    let a = 0;
    let b = (1..n).max_by(|i, j| {
        let di = sub(l(*i), l(a));
        let dj = sub(l(*j), l(a));
        dot(di, di).partial_cmp(&dot(dj, dj)).unwrap_or(std::cmp::Ordering::Equal)
    });
    let Some(b) = b else { return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] };
    let e1 = sub(l(b), l(a));
    let c = (1..n).max_by(|i, j| {
        let ci = cross(e1, sub(l(*i), l(a)));
        let cj = cross(e1, sub(l(*j), l(a)));
        dot(ci, ci).partial_cmp(&dot(cj, cj)).unwrap_or(std::cmp::Ordering::Equal)
    });
    let Some(c) = c else { return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] };
    let frame = |p0: [f64; 3], p1: [f64; 3], p2: [f64; 3]| {
        let x = norm(sub(p1, p0));
        let z = norm(cross(x, sub(p2, p0)));
        let y = cross(z, x);
        [x, y, z]
    };
    let fl = frame(l(a), l(b), l(c));
    let fw = frame(world[a], world[b], world[c]);
    // R = Fw^T · Fl  (columns of Fw ← rows), applied as rows
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (0..3).map(|k| fw[k][i] * fl[k][j]).sum();
        }
    }
    r
}

/// Renders `visuals` at `snap` into an image (software rasterizer; used for thumbnails).
pub fn render_image(visuals: &[Visual], snap: &Snapshot, w: usize, h: usize, dark: bool) -> egui::ColorImage {
    let mut v = View3D { field: Field::None, ..Default::default() };
    v.fit(visuals, snap);
    v.dist *= 0.62;
    let (r, u, f, eye) = v.basis();
    let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(w as f32, h as f32));
    let cam = Cam { eye, r, u, f, focal: rect.width().min(rect.height()) as f64 * 0.5 / (0.5f64 * 0.8).tan(), c: rect.center() };
    let o = DrawOpts::default();
    let Drawn { sc, .. } = v.build_scene(&cam, visuals, snap, snap, &o, dark);
    let bg = if dark { Color32::from_rgb(24, 26, 31) } else { Color32::from_rgb(236, 238, 242) };
    zbuffer_image(&sc.tris, &sc.lines, Pos2::ZERO, w, h, 1.0, bg)
}

/// Software rasterizer with a z-buffer: triangles (per-vertex colors, perspective-correct depth)
/// and depth-tested lines, in parallel row bands. `origin` is the top-left corner of the view
/// (points), `scale` pixels per point.
fn zbuffer_image(tris: &[Tri], lines: &[(Vec<Pos2>, Stroke, f64, Vec<f64>)], origin: Pos2, w: usize, h: usize, scale: f32, bg: Color32) -> egui::ColorImage {
    use rayon::prelude::*;
    const BAND: usize = 32;
    let nb = h.div_ceil(BAND);
    let px = |p: Pos2| ((p.x - origin.x) * scale, (p.y - origin.y) * scale);
    // triangles binned by row band
    let mut bins: Vec<Vec<u32>> = vec![vec![]; nb];
    let tri_px: Vec<[(f32, f32); 3]> = tris.iter().map(|t| t.p.map(px)).collect();
    for (i, t) in tri_px.iter().enumerate() {
        let y0 = t[0].1.min(t[1].1).min(t[2].1).floor().max(0.0) as usize;
        let y1 = t[0].1.max(t[1].1).max(t[2].1).ceil();
        if y1 < 0.0 || y0 >= h {
            continue;
        }
        let y1 = (y1 as usize).min(h - 1);
        for b in y0 / BAND..=y1 / BAND {
            bins[b].push(i as u32);
        }
    }
    // depth-tested line samples (stamped discs), binned the same way
    struct Stamp {
        x: f32,
        y: f32,
        r: f32,
        inv_z: f32,
        c: [f32; 4],
    }
    let mut lbins: Vec<Vec<Stamp>> = (0..nb).map(|_| vec![]).collect();
    for (pts, st, _, ds) in lines {
        if ds.len() != pts.len() || pts.len() < 2 {
            continue;
        }
        let u = st.color.to_srgba_unmultiplied();
        let c = [u[0] as f32, u[1] as f32, u[2] as f32, u[3] as f32 / 255.0];
        let r = (st.width * scale * 0.5).max(0.5);
        for k in 0..pts.len() - 1 {
            let (a, b) = (px(pts[k]), px(pts[k + 1]));
            let (za, zb) = (1.0 / ds[k] as f32, 1.0 / ds[k + 1] as f32);
            let len = ((b.0 - a.0).powi(2) + (b.1 - a.1).powi(2)).sqrt();
            let n = ((len / r.max(0.5)).ceil() as usize).clamp(1, 20000);
            for i in 0..=n {
                let s = i as f32 / n as f32;
                let (x, y) = (a.0 + (b.0 - a.0) * s, a.1 + (b.1 - a.1) * s);
                if x < -r || y < -r || x > w as f32 + r || y > h as f32 + r {
                    continue;
                }
                let inv_z = za + (zb - za) * s;
                let y0 = ((y - r).floor().max(0.0) as usize).min(h - 1);
                let y1 = ((y + r).ceil().max(0.0) as usize).min(h - 1);
                for bnd in y0 / BAND..=y1 / BAND {
                    lbins[bnd].push(Stamp { x, y, r, inv_z, c });
                }
            }
        }
    }
    let mut pixels = vec![bg; w * h];
    pixels.par_chunks_mut(w * BAND).zip(bins.par_iter()).zip(lbins.par_iter()).enumerate().for_each(|(band, ((rows, bin), lbin))| {
        let y_base = band * BAND;
        let nrows = rows.len() / w;
        // inverse depth (larger = nearer)
        let mut zb = vec![0f32; rows.len()];
        let mut col = vec![[bg.r() as f32, bg.g() as f32, bg.b() as f32]; rows.len()];
        for &ti in bin {
            let t = &tris[ti as usize];
            let p = tri_px[ti as usize];
            let area = (p[1].0 - p[0].0) * (p[2].1 - p[0].1) - (p[1].1 - p[0].1) * (p[2].0 - p[0].0);
            if area.abs() < 1e-12 {
                continue;
            }
            let x0 = p[0].0.min(p[1].0).min(p[2].0).floor().max(0.0) as usize;
            let x1 = (p[0].0.max(p[1].0).max(p[2].0).ceil().max(0.0) as usize).min(w - 1);
            let ty0 = p[0].1.min(p[1].1).min(p[2].1).floor().max(y_base as f32) as usize;
            let ty1 = (p[0].1.max(p[1].1).max(p[2].1).ceil().max(0.0) as usize).min(y_base + nrows - 1);
            if x0 > x1 || ty0 > ty1 {
                continue;
            }
            let iz = t.d.map(|d| 1.0 / d.max(1e-9) as f32);
            let cs = t.colors.map(|c| [c.r() as f32, c.g() as f32, c.b() as f32]);
            for y in ty0..=ty1 {
                let py = y as f32 + 0.5;
                for x in x0..=x1 {
                    let pxx = x as f32 + 0.5;
                    let w0 = ((p[1].0 - pxx) * (p[2].1 - py) - (p[1].1 - py) * (p[2].0 - pxx)) / area;
                    let w1 = ((p[2].0 - pxx) * (p[0].1 - py) - (p[2].1 - py) * (p[0].0 - pxx)) / area;
                    let w2 = 1.0 - w0 - w1;
                    if w0 < -1e-5 || w1 < -1e-5 || w2 < -1e-5 {
                        continue;
                    }
                    let z = w0 * iz[0] + w1 * iz[1] + w2 * iz[2];
                    let k = (y - y_base) * w + x;
                    if z > zb[k] {
                        zb[k] = z;
                        col[k] = [0, 1, 2].map(|j| w0 * cs[0][j] + w1 * cs[1][j] + w2 * cs[2][j]);
                    }
                }
            }
        }
        // lines: depth test against the surfaces (slightly biased towards the camera), blended
        for st in lbin {
            let (ya, yb) = (((st.y - st.r).floor().max(y_base as f32)) as usize, ((st.y + st.r).ceil().max(0.0) as usize).min(y_base + nrows - 1));
            let (xa, xb) = ((st.x - st.r).floor().max(0.0) as usize, ((st.x + st.r).ceil().max(0.0) as usize).min(w - 1));
            if ya > yb || xa > xb {
                continue;
            }
            for y in ya..=yb {
                for x in xa..=xb {
                    let d2 = (x as f32 + 0.5 - st.x).powi(2) + (y as f32 + 0.5 - st.y).powi(2);
                    if d2 > st.r * st.r {
                        continue;
                    }
                    let k = (y - y_base) * w + x;
                    if st.inv_z * 1.002 >= zb[k] {
                        let a = st.c[3];
                        for j in 0..3 {
                            col[k][j] = col[k][j] * (1.0 - a) + st.c[j] * a;
                        }
                        if a > 0.99 {
                            zb[k] = zb[k].max(st.inv_z);
                        }
                    }
                }
            }
        }
        for (o, c) in rows.iter_mut().zip(col) {
            *o = Color32::from_rgb(c[0].clamp(0.0, 255.0) as u8, c[1].clamp(0.0, 255.0) as u8, c[2].clamp(0.0, 255.0) as u8);
        }
    });
    egui::ColorImage { size: [w, h], pixels, source_size: Vec2::new(w as f32, h as f32) }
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
