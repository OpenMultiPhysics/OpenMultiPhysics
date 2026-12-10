//! 3D viewer (egui): rigid bodies, FE meshes (beams, shells, solids), joints and
//! boundary-condition markers, colored by displacement, temperature, von Mises stress or scalar
//! field, with orbit / pan / zoom, highlighting and surface picking.
//!
//! The scene is built by the render library (`omp::render`: the world-space [`RenderScene`] extracted from the visuals,
//! then projected on the CPU, in parallel, into screen-space triangles, analytic spheres and depth-tested line
//! segments), then rasterized on the GPU ([`super::view3d_gpu`], wgpu) or, without one, by the software z-buffer
//! rasterizer of the library. This module keeps the widget: camera control, picking, labels, legends and value tags.
//! A frame whose inputs did not change is not rebuilt: the last image is shown again.


use super::render_panel::{self, MediaInput, PanelInfo};
use super::view3d_gpu::{self, GpuView, LiveView};
use eframe::egui::{self, Align2, Color32, FontId, Pos2, Rect, Sense, Shape, Stroke, Vec2};
use omp::assemble::{Anchor, NodeSrc, Visual};
use omp::render::cpu_raster::{self, PickBuffer};
use omp::render::export::{VolumeChoice, VolumeSetting};
use omp::render::live::{LivePreset, LiveSettings, LiveStatus};
use omp::render::project::{Cam, project};
pub use omp::render::project::Scene;
pub use omp::render::scene::{BG_ID, BodyPaint, CadPreview, Field, LiquidSurfaceSet, Mag3dField, Mag3dOpts, NodeValues, PickEntityKind, PickSubId, anchor_point, bbox, colormap};
use omp::render::scene::{RenderScene, SceneCache, SceneOpts, add, append_liquid_cpu_tris, bbox_iter, dot, project_liquids, scale, sub};
use omp::run::Snapshot;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Component and depth per pixel of a software-rendered frame.
pub(super) type CpuPick = PickBuffer;

/// Egui controls of [`Mag3dOpts`] (the options themselves live in the render library).
pub trait Mag3dOptsUi {
    #[allow(dead_code)]
    fn ui(&mut self, ui: &mut egui::Ui);
    fn ui_display_opts(&mut self, ui: &mut egui::Ui, m3d: Option<&omp::mag::viz::Mag3dViz>);
    fn ui_for(&mut self, ui: &mut egui::Ui, m3d: Option<&omp::mag::viz::Mag3dViz>);
}

impl Mag3dOptsUi for Mag3dOpts {
    /// Draws the complete 3D magnetics display controls (field selector, surface heatmap,
    /// cut slice plane, B/H vector glyphs, RK4 B-field streamlines, and |B| isosurface).
    #[allow(dead_code)]
    fn ui(&mut self, ui: &mut egui::Ui) {
        self.ui_for(ui, None);
    }

    /// Draws 3D magnetic tet-mesh display controls without the flat field ComboBox
    /// (used below the unified nested component -> quantity dropdown in `MagOverlay3d`).
    fn ui_display_opts(&mut self, ui: &mut egui::Ui, m3d: Option<&omp::mag::viz::Mag3dViz>) {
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
    fn ui_for(&mut self, ui: &mut egui::Ui, m3d: Option<&omp::mag::viz::Mag3dViz>) {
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
    /// caches of the scene extraction (smoothed normals, adjacency of the meshes)
    pub(super) scene_cache: SceneCache,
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
    /// the host drives orbit / pan / zoom itself (CAD editors): `show` leaves the camera input alone
    pub ext_nav: bool,
    /// display settings for 3D magnetic domains (`CaseResult::mag_3d`)
    pub mag3d: Mag3dOpts,
    /// per-component visual material appearances (by `Component::id`), populated via
    /// [`Self::apply_project_materials`] for CAD/animation rendering
    pub comp_appearances: HashMap<u32, omp::materials::MaterialAppearance>,
    /// folder of the model, for texture paths of the appearances relative to it
    pub model_dir: Option<std::path::PathBuf>,
    /// render preset and settings of the live renderer (Raster: the viewer's own raster below)
    pub live: LiveSettings,
    /// draw the preset selector over the viewport
    pub live_ui: bool,
    /// the live renderer of this view (created when a traced preset is first drawn)
    pub(super) live_view: Option<LiveView>,
    /// the world-space scene the live renderer was given
    pub(super) live_scene: Option<LiveScene>,
    /// why the live renderer is off (the view draws with the raster until the preset changes)
    pub(super) live_err: Option<String>,
    /// status of the live renderer after its last frame
    pub(super) live_status: Option<LiveStatus>,
    /// preset of the previous frame (a change clears `live_err`)
    pub(super) live_prev: LivePreset,
    /// revision counter of `live_scene`
    pub(super) live_rev: u64,
    /// actual screen rect of the top-right live render overlay on the last frame (if drawn)
    pub(super) live_ui_rect: Option<Rect>,
}

/// The world-space scene of the live renderer: the hash of its inputs (without the camera), the scene, the field legend and the
/// revision the renderer knows it by.
pub(super) struct LiveScene {
    key: u64,
    scene: Arc<RenderScene>,
    legend: Option<(&'static str, f32, f32)>,
    rev: u64,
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
            scene_cache: Default::default(),
            frame: None,
            cpu_pick: None,
            gpu: None,
            gpu_failed: false,
            last_motion: f64::NEG_INFINITY,
            box_start: None,
            user_panned: false,
            ext_nav: false,
            mag3d: Mag3dOpts::default(),
            comp_appearances: HashMap::new(),
            model_dir: None,
            live: render_panel::default_settings(),
            live_ui: true,
            live_view: None,
            live_scene: None,
            live_err: None,
            live_status: None,
            live_prev: LivePreset::Raster,
            live_rev: 0,
            live_ui_rect: None,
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
    /// smooth free-surface liquid meshes (VOF LBM and SPH) with physical optical shading
    pub liquids: Vec<LiquidSurfaceSet>,
    /// depth-tested, blended dots (tracer particles, point clouds): position, color (alpha blends), diameter px
    pub dots: Vec<([f64; 3], Color32, f32)>,
    /// spheres of a physical size (Lagrangian particles at their diameter): center, radius [world units], color
    pub spheres: Vec<([f64; 3], f32, Color32)>,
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
    /// scalar volume (CFD / magnetics panels) for the traced presets; the raster ignores it
    pub media: Option<MediaInput>,
    /// capturing an animation frame at full render quality: trace at full resolution and suppress interactive throttling
    pub full_quality_export: bool,
}

/// Convergence status of the live 3D renderer for full-quality screen-capture export.
#[derive(Clone, Copy, Debug)]
pub struct LiveExportState {
    pub live_active: bool,
    pub converged: bool,
    pub spp: u32,
    pub max_spp: u32,
}

fn bbox_opts_valid(visuals: &[Visual], snap: &Snapshot, o: &DrawOpts) -> Option<([f64; 3], [f64; 3])> {
    omp::render::scene::bbox_with(visuals, snap, o.bounds, o.cad_preview, o.mag_3d)
}

fn bbox_opts(visuals: &[Visual], snap: &Snapshot, o: &DrawOpts) -> ([f64; 3], [f64; 3]) {
    bbox_opts_valid(visuals, snap, o).unwrap_or(([-1.0; 3], [1.0; 3]))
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
    /// drawn by the live renderer (`tex` is unused)
    live: bool,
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
            Visual::Mesh { comp, src, nodes, tris, tri_elem, lines, color, name, stress, scalar, efield, line_radius } => {
                self.u64(3);
                self.f32(*line_radius);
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
            Visual::Link { a, b, style, comp, l0, r } => {
                self.u64(4);
                self.f64(*l0);
                self.f64(*r);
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
                self.f64(glyph.pitch);
                self.u64(*comp as u64);
                self.str(name);
            }
            Visual::Valvetrain { comp, name, viz } => {
                self.u64(10);
                self.u64(*comp as u64);
                self.str(name);
                self.u64(Arc::as_ptr(viz) as usize as u64);
                self.u64(viz.slot as u64);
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
        self.u64(s.plastic.len() as u64);
        for m in &s.plastic {
            self.pod(m);
        }
        self.u64(s.particles.len() as u64);
        for m in &s.particles {
            self.pod(m);
        }
        self.pod(&s.scalars);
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

impl View3D {
    /// Populates per-component material appearances from `project.components` and
    /// `project.materials` (falling back to built-in material presets).
    ///
    /// Matches each component's explicit `Component::material` field or string parameter
    /// `"material"` / `"mat"` / `"material_id"` via [`omp::materials::resolve_appearance`].
    pub fn apply_project_materials(&mut self, project: &omp::model::Project) {
        self.comp_appearances.clear();
        for c in &project.components {
            let mat_id = c.material.as_deref().filter(|s| !s.trim().is_empty()).or_else(|| {
                ["material", "mat", "material_id"].iter().find_map(|key| match c.params.get(*key) {
                    Some(omp::model::Value::Text(s) | omp::model::Value::Choice(s)) if !s.trim().is_empty() => Some(s.as_str()),
                    _ => None,
                })
            });
            if let Some(id) = mat_id {
                let app = omp::materials::resolve_appearance(&project.materials, id);
                self.comp_appearances.insert(c.id, app);
            }
        }
    }

    /// Sets or overrides the visual material appearance for a single component ID.
    #[allow(dead_code)]
    pub fn set_comp_appearance(&mut self, comp_id: u32, appearance: omp::materials::MaterialAppearance) {
        self.comp_appearances.insert(comp_id, appearance);
    }

    /// Clears all per-component visual material appearances.
    #[allow(dead_code)]
    pub fn clear_comp_appearances(&mut self) {
        self.comp_appearances.clear();
    }

    /// Screen rectangle occupied by the top-right live render preset selector and status line,
    /// or `None` when hidden. Other overlays in the same viewport (legends, orientation gizmo)
    /// position themselves below this rect and exclude it from viewport camera input.
    pub fn live_ui_rect(&self, rect: Rect) -> Option<Rect> {
        if !(self.live_ui && view3d_gpu::available() && rect.width() > 220.0) {
            return None;
        }
        if let Some(r) = self.live_ui_rect
            && rect.intersects(r)
        {
            return Some(r);
        }
        let has_status = self.live_err.is_some() || (self.live_status.is_some() && self.live.preset != LivePreset::Raster);
        let h = if has_status { 48.0 } else { 28.0 };
        Some(Rect::from_min_max(
            Pos2::new(rect.right() - 340.0_f32.min(rect.width() - 16.0), rect.top() + 4.0),
            Pos2::new(rect.right() - 8.0, rect.top() + 4.0 + h),
        ))
    }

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

    /// The geometry options of the render library for this view and draw call.
    fn scene_opts<'b>(&'b self, o: &'b DrawOpts<'_>, reference: &'b Snapshot, dark: bool) -> SceneOpts<'b> {
        SceneOpts {
            reference,
            field: self.field,
            show_names: self.show_names,
            show_ground: self.show_ground,
            show_axes: self.show_axes,
            show_glyphs: self.show_glyphs,
            dark,
            cmap: self.cmap,
            target: self.target,
            appearances: Some(&self.comp_appearances),
            mag3d: self.mag3d,
            t_range: o.t_range,
            highlight: &o.highlight,
            comp_colors: &o.comp_colors,
            values: o.values,
            bounds: o.bounds,
            surfaces: &o.surfaces,
            meshes: &o.meshes,
            liquids: &o.liquids,
            lines3d: &o.lines3d,
            polylines: &o.polylines,
            dots: &o.dots,
            spheres: &o.spheres,
            cad_preview: o.cad_preview,
            paint: o.paint,
            mag_3d: o.mag_3d,
            mag_3d_frame: o.mag_3d_frame,
            mag_3d_phase: o.mag_3d_phase,
        }
    }

    /// Builds the projected scene (triangles, spheres, line segments, labels) and the field legend.
    fn build_scene<'c>(&self, cam: &'c Cam, visuals: &[Visual], snap: &Snapshot, reference: &Snapshot, o: &DrawOpts, dark: bool) -> (Scene<'c>, Option<(&'static str, f32, f32)>) {
        let so = self.scene_opts(o, reference, dark);
        let rs = RenderScene::extract(visuals, snap, &so, cam, true, &self.scene_cache);
        (project(&rs, cam), rs.legend)
    }

    /// Hash of the camera and the viewport (the part of the frame key that the live renderer's scene does not depend on).
    fn cam_key(&self, rect: Rect, px: (usize, usize)) -> u64 {
        let mut k = KeyHasher { h: 0x1319_8A2E_0370_7344, seen: HashSet::new() };
        for x in [self.yaw, self.pitch, self.dist] {
            k.f64(x);
        }
        k.pod(&self.target);
        k.u64(self.ortho as u64);
        for x in [rect.min.x, rect.min.y, rect.max.x, rect.max.y] {
            k.f32(x);
        }
        k.u64(px.0 as u64);
        k.u64(px.1 as u64);
        k.h
    }

    /// Hash of everything the image (and the overlay built with it) depends on; without `with_cam` the camera and the viewport
    /// are left out (the key of the world-space scene).
    #[allow(clippy::too_many_arguments)]
    /// Reports whether the live path tracer (Enhanced / Path traced) is active and has converged on the latest scene revision.
    pub fn live_export_state(&self) -> LiveExportState {
        let max_spp = self.live.max_spp.max(1);
        let live_on = view3d_gpu::available() && self.live.preset != LivePreset::Raster && self.live_err.is_none();
        if !live_on {
            return LiveExportState { live_active: false, converged: true, spp: 0, max_spp };
        }
        let (Some(ls), Some(lv)) = (&self.live_scene, &self.live_view) else {
            return LiveExportState { live_active: true, converged: false, spp: 0, max_spp };
        };
        let (st, err, rendered_rev) = lv.status_with_rev();
        if err.is_some() {
            return LiveExportState { live_active: false, converged: true, spp: 0, max_spp };
        }
        match st {
            Some(s) if rendered_rev == Some(ls.rev) => LiveExportState {
                live_active: true,
                converged: s.converged,
                spp: s.spp,
                max_spp,
            },
            _ => LiveExportState { live_active: true, converged: false, spp: 0, max_spp },
        }
    }

    fn frame_key(&self, visuals: &[Visual], snap: &Snapshot, reference: &Snapshot, o: &DrawOpts, rect: Rect, px: (usize, usize), dark: bool, gpu: bool, with_cam: bool) -> u64 {
        let mut k = KeyHasher { h: 0x243F_6A88_85A3_08D3, seen: HashSet::new() };
        if with_cam {
            for x in [self.yaw, self.pitch, self.dist] {
                k.f64(x);
            }
            k.pod(&self.target);
            for x in [rect.min.x, rect.min.y, rect.max.x, rect.max.y] {
                k.f32(x);
            }
            k.u64(px.0 as u64);
            k.u64(px.1 as u64);
        } else if self.show_ground {
            // the ground grid is centered on the target
            k.pod(&self.target);
        }
        k.u64(o.media.as_ref().map_or(0, |m| m.key));
        k.u64(self.field as u64);
        k.u64(self.show_names as u64 | (self.show_ground as u64) << 1 | (self.show_axes as u64) << 2 | (dark as u64) << 3 | (gpu as u64) << 4 | (self.show_glyphs as u64) << 5 | (self.ortho as u64) << 6);
        k.str(self.cmap.map(|c| c.name()).unwrap_or(""));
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
        if !self.comp_appearances.is_empty() {
            let mut apps: Vec<(u32, &omp::materials::MaterialAppearance)> = self.comp_appearances.iter().map(|(&id, a)| (id, a)).collect();
            apps.sort_unstable_by_key(|(id, _)| *id);
            k.u64(apps.len() as u64);
            for (id, a) in apps {
                k.u64(id as u64);
                k.u64(u32::from_le_bytes(a.color) as u64);
                k.f32(a.metallic);
                k.f32(a.roughness);
                k.f32(a.opacity);
            }
        } else {
            k.u64(0);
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
        k.u64(o.liquids.len() as u64);
        for l in &o.liquids {
            k.pod(&l.verts);
            k.pod(&l.tris);
            k.pod(&l.normals);
            k.pod(&l.foam);
            k.pod(&l.field_colors);
            k.u64(l.style as u64);
            k.f32(l.opacity);
            k.f32(l.foam_strength);
            k.f32(l.field_blend);
        }
        k.u64(o.paint.map_or(0, |p| p.key ^ 0x9E37_79B9_7F4A_7C15));
        k.u64(o.dots.len() as u64);
        for (p, c, d) in &o.dots {
            k.pod(p);
            k.color(*c);
            k.f32(*d);
        }
        k.u64(o.spheres.len() as u64);
        for (p, r, c) in &o.spheres {
            k.pod(p);
            k.f32(*r);
            k.color(*c);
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
        let bg = if dark { Color32::from_gray(26) } else { Color32::from_rgb(236, 238, 242) };
        painter.rect_filled(rect, 0.0, bg);
        let shift = ui.input(|i| i.modifiers.shift);
        let primary_tool = o.paint_mode || o.box_select;
        let orbit_btn = if primary_tool { egui::PointerButton::Secondary } else { egui::PointerButton::Primary };
        let mut moved = false;
        if !self.ext_nav && resp.dragged_by(orbit_btn) && !shift {
            let d = resp.drag_delta();
            self.yaw -= d.x as f64 * 0.008;
            self.pitch = (self.pitch + d.y as f64 * 0.008).clamp(-1.5, 1.5);
            moved |= d != Vec2::ZERO;
        }
        let (r, u, f, mut eye) = self.basis();
        let pan = resp.dragged_by(egui::PointerButton::Middle) || (resp.dragged_by(orbit_btn) && shift) || (!primary_tool && resp.dragged_by(egui::PointerButton::Secondary));
        if pan && !self.ext_nav {
            let d = resp.drag_delta();
            if d != Vec2::ZERO {
                let k = self.dist * 0.0015;
                self.target = add(self.target, add(scale(r, -d.x as f64 * k), scale(u, d.y as f64 * k)));
                self.user_panned = true;
                moved = true;
            }
        }
        ev.hovered = resp.hovered();
        if resp.hovered() && !self.ext_nav {
            let s = ui.input(|i| i.smooth_scroll_delta.y + (i.zoom_delta() - 1.0) * 200.0);
            if s != 0.0 {
                self.dist *= (-(s as f64) * 0.002).exp();
                moved = true;
            }
        }
        if resp.double_clicked() && !self.ext_nav {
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

        // the live renderer (Enhanced / Path traced): its failure or the preset change decides which path draws
        if let Some(lv) = &self.live_view {
            let (st, err) = lv.status();
            if st.is_some() {
                self.live_status = st;
            }
            if let Some(e) = err {
                eprintln!("3D view: live renderer failed, drawing with the raster: {e}");
                self.live_err = Some(e);
                self.live_view = None;
                self.live_status = None;
            }
        }
        if self.live.preset != self.live_prev {
            self.live_prev = self.live.preset;
            self.live_err = None;
            self.live_status = None;
        }
        let live_on = view3d_gpu::available() && self.live.preset != LivePreset::Raster && self.live_err.is_none();
        if live_on {
            render_panel::want_volume();
        } else {
            self.live_scene = None;
        }
        let interacting = !o.full_quality_export && (moved || resp.dragged() || o.animating || now - self.last_motion < 0.2);

        // resolution: full on the GPU; the software renderer caps the pixel count, lower while the
        // camera moves or an animation plays
        let ppp = ui.ctx().pixels_per_point();
        let use_gpu = !self.gpu_failed && view3d_gpu::available();
        let low_res = !o.full_quality_export && !use_gpu && !live_on && (o.animating || now - self.last_motion < 0.25);
        let budget = if low_res { 1.5e6 } else { 4.0e6 };
        let px_scale = if use_gpu { ppp } else { ppp.min((budget / (rect.width() * rect.height()).max(1.0)).sqrt()).max(0.5) };
        let (wpx, hpx) = ((rect.width() * px_scale).round().max(1.0) as usize, (rect.height() * px_scale).round().max(1.0) as usize);
        let scene_key = self.frame_key(visuals, snap, reference, o, rect, (wpx, hpx), dark, use_gpu, !live_on);
        let key = if live_on { scene_key.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ self.cam_key(rect, (wpx, hpx)) ^ 1 } else { scene_key };
        if self.frame.as_ref().is_none_or(|fr| fr.key != key || fr.live != live_on) {
            if live_on {
                // world-space scene for the renderer (new revision when its inputs change; a moving camera keeps it), and the
                // overlay of egui projected through the current camera
                if self.live_scene.as_ref().is_none_or(|s| s.key != scene_key) {
                    let mut rs = {
                        let so = self.scene_opts(o, reference, dark);
                        RenderScene::extract(visuals, snap, &so, &cam, true, &self.scene_cache)
                    };
                    rs.media = o.media.as_ref().map(|m| m.media.clone());
                    rs.base_dir = self.model_dir.clone();
                    self.live_rev += 1;
                    self.live_scene = Some(LiveScene { key: scene_key, legend: rs.legend, scene: Arc::new(rs), rev: self.live_rev });
                }
                if let Some(ls) = &self.live_scene {
                    let (labels, anchors, overlay) = project_overlay(&ls.scene, &cam);
                    self.frame = Some(Frame { key, cam, labels, anchors, legend: ls.legend, overlay, tex: egui::TextureId::default(), on_gpu: false, low_res: false, live: true });
                }
            } else {
                let (mut sc, legend) = self.build_scene(&cam, visuals, snap, reference, o, dark);
                let mut shown = None;
                if use_gpu {
                    let liquid_tris = project_liquids(&o.liquids, &cam);
                    let gv = self.gpu.get_or_insert_with(GpuView::default);
                    match gv.render(&sc, &liquid_tris, rect.min, wpx as u32, hpx as u32, px_scale, bg) {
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
                        if !o.liquids.is_empty() {
                            append_liquid_cpu_tris(&mut sc, &o.liquids, &cam);
                        }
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
                self.frame = Some(Frame { key, cam, labels: sc.labels, anchors, legend, overlay: sc.overlay, tex, on_gpu, low_res, live: false });
            }
        }
        let Some(fr) = self.frame.as_ref() else { return ev };
        if fr.low_res && !o.animating {
            // sharpen once the camera rests
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(260));
        }

        // picking: the component / sub-entity and depth of the pixel under the cursor
        if let Some(pp) = resp.hover_pos() {
            let hit = if fr.live {
                // the live renderer returns the component only: no depth for the hover point
                let (x, y) = (((pp.x - rect.min.x) * ppp).clamp(0.0, wpx as f32 - 1.0) as u32, ((pp.y - rect.min.y) * ppp).clamp(0.0, hpx as f32 - 1.0) as u32);
                self.live_view.as_ref().and_then(|lv| lv.pick(x, y)).map(|id| (id, f32::INFINITY))
            } else if fr.on_gpu {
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
            let surf_hit = if fr.live { hit.filter(|h| h.0 != BG_ID) } else { hit.filter(|h| h.0 != BG_ID && h.1 > 0.0 && h.1.is_finite()) };
            // Check explicit pick_points (vertices or mesh nodes) within 9 px first, respecting surface occlusion
            let mut pt_hit: Option<([f64; 3], u32, f32)> = None;
            if !o.pick_points.is_empty() {
                let max_z = if fr.live { f64::INFINITY } else { surf_hit.map(|h| h.1 as f64 * 1.03).unwrap_or(f64::INFINITY) };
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
                        if !fr.live {
                            ev.hover_point = Some(fr.cam.unproject(pp, z as f64));
                        }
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

        if fr.live {
            if let Some(ls) = &self.live_scene {
                let mut settings = self.live.clone();
                if o.full_quality_export {
                    settings.resolution_scale = 1.0;
                }
                settings.volume = match &o.media {
                    Some(m) => m.setting.clone(),
                    None => VolumeSetting { choice: VolumeChoice::None, ..Default::default() },
                };
                let lv = self.live_view.get_or_insert_with(LiveView::new);
                painter.add(lv.callback(rect, ls.scene.clone(), ls.rev, fr.cam, wpx as u32, hpx as u32, settings, interacting));
            }
            // accumulation goes on while the image is not converged
            if interacting || self.live_status.as_ref().is_none_or(|s| !s.converged) {
                ui.ctx().request_repaint();
            }
        } else {
            painter.image(fr.tex, rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        }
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
        // render preset selector and status over the top right corner (drawn before legends so
        // legends can sit strictly below its actual height without overlapping it)
        self.live_ui_rect = None;
        if self.live_ui && view3d_gpu::available() && rect.width() > 220.0 {
            let bar = Rect::from_min_max(Pos2::new(rect.right() - 340.0f32.min(rect.width() - 16.0), rect.top() + 4.0), Pos2::new(rect.right() - 8.0, rect.top() + 80.0));
            let salt = format!("v3d_live_{:p}", self as *const Self);
            let mut changed = false;
            let resp = ui.scope_builder(egui::UiBuilder::new().max_rect(bar).layout(egui::Layout::top_down(egui::Align::Max)), |ui| {
                let info = PanelInfo { status: self.live_status.as_ref(), note: self.live_err.as_deref() };
                changed = render_panel::overlay(ui, &mut self.live, info, &salt);
            });
            self.live_ui_rect = Some(resp.response.rect);
            if changed {
                ui.ctx().request_repaint();
            }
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
        let mut all_legends: Vec<(Rect, String, f32, f32)> = Vec::new();
        for (i, (lab, lo, hi)) in o.legends.iter().enumerate() {
            // to the left of the main legend, one column per legend
            let r2 = Rect::from_min_max(rect.min, Pos2::new(rect.right() - 84.0 * (i + 1) as f32, rect.bottom()));
            all_legends.push((r2, lab.clone(), *lo, *hi));
        }
        if let Some((lab, lo, hi)) = &o.legend {
            all_legends.push((rect, lab.clone(), *lo, *hi));
        } else if let Some((lab, lo, hi)) = fr.legend {
            // the scalar field's legend carries the field's own name
            let lab = if lab == "\u{1}field" { if o.field_label.is_empty() { "field" } else { o.field_label.as_str() } } else { lab };
            all_legends.push((rect, lab.to_string(), lo, hi));
        }
        if !all_legends.is_empty() {
            let legend_top = self.live_ui_rect.map_or(rect.top() + 8.0, |r| r.bottom() + 8.0);
            let galleys: Vec<Arc<egui::Galley>> = all_legends.iter().map(|(_, lab, _, _)| painter.layout(lab.clone(), FontId::proportional(11.0), tc, 78.0)).collect();
            let max_label_h = galleys.iter().map(|g| g.size().y).fold(0.0_f32, f32::max);
            let bar_top = legend_top + max_label_h + 4.0;
            let bar_h = 160.0_f32.min((rect.bottom() - bar_top - 26.0).max(40.0));
            for ((col_rect, _, lo, hi), g) in all_legends.into_iter().zip(galleys) {
                draw_legend(&painter, col_rect, bar_top, bar_h, g, lo, hi, tc, &cm);
            }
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
        Cam::basis(self.yaw, self.pitch, self.dist, self.target)
    }
}

/// The part of `project` that egui draws (labels, value-tag anchors, joint markers) of a world-space scene, without its triangles.
#[allow(clippy::type_complexity)]
fn project_overlay(rs: &RenderScene, cam: &Cam) -> (Vec<(Pos2, String, Color32)>, HashMap<u32, Pos2>, Vec<(Vec<Pos2>, Stroke)>) {
    let mut anchors: HashMap<u32, Pos2> = HashMap::new();
    for (c, p) in &rs.anchors {
        if let Some(s) = cam.p(*p) {
            anchors.entry(*c).or_insert(s.0);
        }
    }
    let overlay = rs.overlay.iter().filter_map(|d| cam.p(d.p).map(|s| (vec![s.0, s.0 + Vec2::new(0.1, 0.0)], Stroke::new(d.size, d.color)))).collect();
    let labels = rs.labels.iter().filter_map(|(p, t, c)| cam.p(*p).map(|s| (s.0, t.clone(), *c))).collect();
    (labels, anchors, overlay)
}

#[allow(clippy::too_many_arguments)]
fn draw_legend(painter: &egui::Painter, rect: Rect, bar_top: f32, h: f32, g: Arc<egui::Galley>, lo: f32, hi: f32, tc: Color32, cm: &dyn Fn(f32) -> Color32) {
    let bar = Rect::from_min_size(Pos2::new(rect.right() - 34.0, bar_top), Vec2::new(14.0, h));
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
    let bg = if dark { Color32::from_gray(26) } else { Color32::from_rgb(236, 238, 242) };
    zbuffer_image(&sc, Pos2::ZERO, w, h, 1.0, bg, false).0
}

/// Software z-buffer rendering of a projected scene as an egui image (see [`cpu_raster::rasterize`]).
fn zbuffer_image(sc: &Scene, origin: Pos2, w: usize, h: usize, scale: f32, bg: Color32, pick: bool) -> (egui::ColorImage, Option<CpuPick>) {
    let r = cpu_raster::rasterize(sc, origin, w, h, scale, bg, pick);
    (egui::ColorImage { size: [w, h], pixels: r.pixels, source_size: Vec2::new(w as f32, h as f32) }, r.pick)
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

/// One frame of the scripted scene check (`OMP_SCENE_BASELINE`, see `scene_baseline.rs`): the projected scene
/// of one of two fixed cameras ([`omp::render::baseline`]), handed to `hash`, and its software rendering at `w` x `h`.
pub(super) fn baseline_frame(visuals: &[Visual], snap: &Snapshot, variant: u8, w: usize, h: usize, hash: &mut dyn FnMut(&Scene)) -> egui::ColorImage {
    let b = omp::render::baseline::baseline_scene(visuals, snap, variant, w, h, true);
    let sc = project(&b.scene, &b.cam);
    hash(&sc);
    zbuffer_image(&sc, Pos2::ZERO, w, h, 1.0, b.bg, false).0
}

/// [`baseline_frame`] for one 3D magnetics case of the scene check ([`omp::render::baseline::mag_cases`]).
pub(super) fn baseline_mag_frame(scenario: &omp::render::baseline::MagScenario, case: &omp::render::baseline::MagCase, variant: u8, w: usize, h: usize, hash: &mut dyn FnMut(&Scene)) -> Option<egui::ColorImage> {
    let b = omp::render::baseline::mag_case_scene(scenario, case, variant, w, h, true)?;
    let sc = project(&b.scene, &b.cam);
    hash(&sc);
    Some(zbuffer_image(&sc, Pos2::ZERO, w, h, 1.0, b.bg, false).0)
}

