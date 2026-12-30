//! 3D viewer (egui): rigid bodies, FE meshes (beams, shells, solids), joints and
//! boundary-condition markers, colored by displacement, temperature, von Mises stress or scalar
//! field, with orbit / pan / zoom, highlighting and surface picking.
//!
//! The scene is built by the render library (`omp::render`: the world-space [`RenderScene`] extracted from the visuals,
//! then projected on the CPU, in parallel, into screen-space triangles, analytic spheres and depth-tested line
//! segments), then rasterized on the GPU ([`super::view3d_gpu`], wgpu) or, without one, by the software z-buffer
//! rasterizer of the library. This module keeps the widget: camera control, picking, labels, legends and value tags.
//! A frame whose inputs did not change is not rebuilt: the last image is shown again.

use super::geom_nav;
use super::render_panel::{self, MediaInput, PanelInfo};
use super::robotics_viz;
use super::theme;
use super::view3d_gpu::{
    self, BodyTransform, GpuView, LiveView, RetainedDraw, RetainedFrame, RetainedMeshCache, RetainedVert,
};
use eframe::egui::{self, Align2, Color32, CornerRadius, FontId, Pos2, Rect, Sense, Shape, Stroke, StrokeKind, Vec2};
use omp::assemble::{Anchor, NodeSrc, TriSurf, Visual, qrot};
use omp::render::cpu_raster::{self, PickBuffer};
use omp::render::export::{VolumeChoice, VolumeSetting};
use omp::render::live::{LivePreset, LiveSettings, LiveStatus};
pub use omp::render::project::Scene;
use omp::render::project::{Cam, NEAR, project};
pub use omp::render::scene::{
    BG_ID, BodyPaint, CadPreview, Field, LiquidSurfaceSet, Mag3dField, Mag3dOpts, NodeValues, PickEntityKind,
    PickSubId, anchor_point, bbox, colormap,
};
use omp::render::scene::{
    RenderScene, SceneCache, SceneOpts, WorldSeg, WorldSphere, WorldTri, add, append_liquid_cpu_tris,
    corner_normals, cross, dot, mesh_node, norm, project_liquids, scale, sub,
};
use omp::run::Snapshot;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock, Weak};

/// Component and depth per pixel of a software-rendered frame.
pub(super) type CpuPick = PickBuffer;

/// Stable identity of a toggleable part entry in the 3D Animation parts tree.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum PartKey {
    /// Named visual (or repeated instances sharing the same component and name, e.g. granular particles)
    Named { comp: u32, name: String },
    /// Unnamed mechanical link (spring, rod, actuator) belonging to `comp`
    Link(u32),
    /// Vehicle terrain / deformable soil belonging to `comp`
    Terrain(u32),
    /// Ground floor plane
    Floor,
}

/// Maps a scene [`Visual`] to its toggleable [`PartKey`] in the Animation parts tree.
pub fn part_key(v: &Visual) -> PartKey {
    match v {
        Visual::Body { comp, name, .. } => {
            PartKey::Named { comp: *comp, name: if name.is_empty() { format!("Body #{comp}") } else { name.clone() } }
        }
        Visual::GearMesh { comp, name, .. } => {
            PartKey::Named { comp: *comp, name: if name.is_empty() { format!("Gear #{comp}") } else { name.clone() } }
        }
        Visual::Mesh { comp, name, .. } => {
            PartKey::Named { comp: *comp, name: if name.is_empty() { format!("Mesh #{comp}") } else { name.clone() } }
        }
        Visual::Particles { comp, name, .. } => PartKey::Named {
            comp: *comp,
            name: if name.is_empty() { format!("Particles #{comp}") } else { name.clone() },
        },
        Visual::Valvetrain { comp, name, .. } => PartKey::Named {
            comp: *comp,
            name: if name.is_empty() { format!("Valvetrain #{comp}") } else { name.clone() },
        },
        Visual::Joint { comp, name, .. } | Visual::Glyph { comp, name, .. } => {
            PartKey::Named { comp: *comp, name: if name.is_empty() { format!("Joint #{comp}") } else { name.clone() } }
        }
        Visual::Marker { comp, name, .. } => {
            PartKey::Named { comp: *comp, name: if name.is_empty() { format!("Marker #{comp}") } else { name.clone() } }
        }
        Visual::Link { comp, .. } => PartKey::Link(*comp),
        Visual::Terrain { comp, .. } => PartKey::Terrain(*comp),
        Visual::Floor { .. } => PartKey::Floor,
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
    /// reference bounds for "follow whole model" stabilization (prevents limb/AABB breathing bounce)
    pub(super) follow_anchor: Option<(u64, [f64; 3], [f64; 3])>,
    /// color map of field coloring (`wbm` subset for render scene compatibility)
    pub cmap: Option<wbm::render::Colormap>,
    /// full 7-colormap selection (Default, Diverging, Viridis, Turbo, Phase, Coolwarm, Plasma)
    pub colormap: omp::colormap::Colormap,
    /// true once the user manually picked a colormap (suppresses auto Viridis/Coolwarm switching)
    pub colormap_manual: bool,
    /// last `cmap` value written by [`Self::set_colormap`] so external writes to `self.cmap` are respected
    pub(super) last_wbm_cmap: Option<wbm::render::Colormap>,
    /// image of the software renderer
    pub tex: Option<egui::TextureHandle>,
    /// draw floors and vehicle terrains
    pub show_ground: bool,
    /// draw an axis arrow at each joint
    pub show_axes: bool,
    /// draw joints, motors, gears and belts as parts (revolute pin, motor housing and rotor, gear teeth, belt)
    pub show_glyphs: bool,
    /// parts hidden via the Animation viewer's Parts tree
    pub hidden_parts: HashSet<PartKey>,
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
    /// cached non-blocking CPU hover ray-pick in live mode: `((scene_rev, cam_key, px, py), hit)`
    pub(super) live_pick_cache: Option<((u64, u64, i32, i32), Option<(u32, f32, [f64; 3])>)>,
    /// actual screen rect of the right-side live render overlay on the last frame (if drawn)
    pub(super) live_ui_rect: Option<Rect>,
    /// built-in navigation overlay state for Results/Animation views (`ext_nav == false`)
    pub(super) nav: geom_nav::NavState,
    /// cached collision-free label placements (recomputed only when frame key, rect, or theme changes)
    pub(super) label_cache: Option<LabelCache>,
    /// per-legend user collapse override (keyed by legend label; absent = auto-fit to viewport height)
    pub(super) legend_collapsed: HashMap<String, bool>,
    /// optional user-pinned `(min, max)` value range per legend label (in native field units)
    pub legend_ranges: HashMap<String, (f32, f32)>,
    /// screen rects of rendered legend cards / collapsed side tabs on the last frame (for input exclusion)
    pub(super) legend_rects: Vec<Rect>,
    /// screen rect of the bottom-right render status readout on the last frame (overlays keep clear of it)
    pub(super) perf_rect: Option<Rect>,
    /// persistent GPU-retained static rigid-body mesh & incremental soil tile cache
    pub(super) retained: RetainedState,
    /// cached content hashes of immutable `TriSurf` buffers (avoids re-hashing megabytes per frame in `frame_key`)
    pub(super) surf_hashes: HashMap<usize, (Weak<TriSurf>, u64)>,
    /// cached content hashes of immutable soil tile height buffers
    pub(super) soil_hashes: HashMap<usize, (Weak<Vec<f32>>, u64)>,
}

/// Host-side synchronization state for [`RetainedMeshCache`]: tracks the current `Visual` list
/// generation, weak pointer guards against ABA address reuse, precomputed local AABBs for O(1)
/// per-frame bounding boxes, and lightweight body-size stubs for dynamic joint/glyph sizing.
#[derive(Default)]
pub(super) struct RetainedState {
    visuals_key: u64,
    scene_gen: u64,
    frame_stamp: u64,
    surf_guards: Vec<(usize, Weak<TriSurf>)>,
    height_guards: Vec<(usize, Weak<Vec<f32>>)>,
    body_local_aabbs: HashMap<usize, ([f64; 3], [f64; 3])>,
    body_size_stubs: Vec<Visual>,
    cache: RetainedMeshCache,
}

impl RetainedState {
    fn is_synced(&self, vkey: u64) -> bool {
        self.scene_gen != 0
            && self.visuals_key == vkey
            && self.surf_guards.iter().all(|(_, w)| w.strong_count() > 0)
            && self.height_guards.iter().all(|(_, w)| w.strong_count() > 0)
    }
}

pub(super) struct LabelCache {
    key: u64,
    dark: bool,
    rect: Rect,
    placed: Vec<(Pos2, Rect, String, Color32)>,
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
            follow_anchor: None,
            cmap: Some(wbm::render::Colormap::Viridis),
            colormap: omp::colormap::Colormap::Viridis,
            colormap_manual: false,
            last_wbm_cmap: Some(wbm::render::Colormap::Viridis),
            tex: None,
            show_ground: true,
            show_axes: false,
            show_glyphs: false,
            hidden_parts: HashSet::new(),
            scene_cache: Default::default(),
            frame: None,
            cpu_pick: None,
            gpu: None,
            gpu_failed: false,
            last_motion: f64::NEG_INFINITY,
            box_start: None,
            user_panned: false,
            ext_nav: false,
            mag3d: Mag3dOpts { show_vectors: false, ..Default::default() },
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
            live_pick_cache: None,
            live_ui_rect: None,
            nav: geom_nav::NavState::default(),
            label_cache: None,
            legend_collapsed: HashMap::new(),
            legend_ranges: HashMap::new(),
            legend_rects: Vec::new(),
            perf_rect: None,
            retained: RetainedState::default(),
            surf_hashes: HashMap::new(),
            soil_hashes: HashMap::new(),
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
    /// shared cached batches of physical-size spheres (zero-clone SPH / particle batches)
    pub sphere_batches: Vec<Arc<Vec<([f64; 3], f32, Color32)>>>,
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

// Selection highlight color uses `theme::vp_select(dark)` dynamically.

/// Expands a bounding box by the tube radius of 1D mesh visuals (`tris.is_empty() && !lines.is_empty() && line_radius > 0`),
/// such as `vbd_body` cables/rods and `spatial_tendon` routed polylines, so slender 1D geometries auto-frame cleanly.
fn expand_bbox_for_1d_meshes(
    visuals: &[Visual],
    snap: &Snapshot,
    mut b: Option<([f64; 3], [f64; 3])>,
) -> Option<([f64; 3], [f64; 3])> {
    let mut lo = b.map_or([f64::INFINITY; 3], |x| x.0);
    let mut hi = b.map_or([f64::NEG_INFINITY; 3], |x| x.1);
    let mut touched = false;
    let mut addp = |p: [f64; 3], r: f64| {
        if !p.iter().all(|v| v.is_finite()) {
            return;
        }
        for k in 0..3 {
            lo[k] = lo[k].min(p[k] - r);
            hi[k] = hi[k].max(p[k] + r);
        }
        touched = true;
    };
    for v in visuals {
        if let Visual::Mesh { src, nodes, tris, lines, line_radius, .. } = v
            && tris.is_empty()
            && !lines.is_empty()
            && *line_radius > 0.0
        {
            let r = *line_radius as f64;
            if !nodes.is_empty() {
                for k in 0..nodes.len() as u32 {
                    addp(mesh_node(snap, *src, nodes, k), r);
                }
            } else if let NodeSrc::Mp(m) = *src
                && let Some(pts) = snap.mp.get(m)
            {
                for p in pts {
                    addp([p[0] as f64, p[1] as f64, p[2] as f64], r);
                }
            }
        }
    }
    if touched && lo[0].is_finite() {
        b = Some((lo, hi));
    }
    b
}

fn bbox_opts_valid(visuals: &[Visual], snap: &Snapshot, o: &DrawOpts) -> Option<([f64; 3], [f64; 3])> {
    let b = omp::render::scene::bbox_with(visuals, snap, o.bounds, o.cad_preview, o.mag_3d);
    expand_bbox_for_1d_meshes(visuals, snap, b)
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

/// Process-wide `Weak`-guarded content-hash caches for immutable `Visual::Mesh` and
/// `Visual::Terrain` buffers so `frame_key` never re-hashes large geometry arrays each frame.
struct MeshHashEntry {
    nodes: Weak<Vec<i32>>,
    tris: Weak<Vec<[u32; 3]>>,
    tri_elem: Weak<Vec<u32>>,
    lines: Weak<Vec<[u32; 2]>>,
    hash: u64,
}

impl MeshHashEntry {
    fn alive(&self) -> bool {
        self.nodes.strong_count() > 0
            && self.tris.strong_count() > 0
            && self.tri_elem.strong_count() > 0
            && self.lines.strong_count() > 0
    }
}

static MESH_HASH_CACHE: OnceLock<Mutex<HashMap<[usize; 4], MeshHashEntry>>> = OnceLock::new();
static TERRAIN_HASH_CACHE: OnceLock<Mutex<HashMap<usize, (Weak<Vec<f32>>, u64)>>> = OnceLock::new();

fn cached_mesh_hash(
    nodes: &Arc<Vec<i32>>,
    tris: &Arc<Vec<[u32; 3]>>,
    tri_elem: &Arc<Vec<u32>>,
    lines: &Arc<Vec<[u32; 2]>>,
) -> u64 {
    let key = [
        Arc::as_ptr(nodes) as usize,
        Arc::as_ptr(tris) as usize,
        Arc::as_ptr(tri_elem) as usize,
        Arc::as_ptr(lines) as usize,
    ];
    let cache = MESH_HASH_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(map) = cache.lock()
        && let Some(e) = map.get(&key)
        && e.alive()
    {
        return e.hash;
    }
    let mut kh = KeyHasher { h: 0x517C_C1B7_2722_0A95, seen: HashSet::new() };
    kh.pod(nodes.as_slice());
    kh.pod(tris.as_slice());
    kh.pod(tri_elem.as_slice());
    kh.pod(lines.as_slice());
    let hash = kh.h;
    if let Ok(mut map) = cache.lock() {
        if map.len() > 256 {
            map.retain(|_, e| e.alive());
        }
        map.insert(
            key,
            MeshHashEntry {
                nodes: Arc::downgrade(nodes),
                tris: Arc::downgrade(tris),
                tri_elem: Arc::downgrade(tri_elem),
                lines: Arc::downgrade(lines),
                hash,
            },
        );
    }
    hash
}

fn cached_terrain_hash(heights: &Arc<Vec<f32>>) -> u64 {
    let key = Arc::as_ptr(heights) as usize;
    let cache = TERRAIN_HASH_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(map) = cache.lock()
        && let Some((w, h)) = map.get(&key)
        && w.strong_count() > 0
    {
        return *h;
    }
    let mut kh = KeyHasher { h: 0x517C_C1B7_2722_0A95, seen: HashSet::new() };
    kh.pod(heights.as_slice());
    let hash = kh.h;
    if let Ok(mut map) = cache.lock() {
        if map.len() > 256 {
            map.retain(|_, (w, _)| w.strong_count() > 0);
        }
        map.insert(key, (Arc::downgrade(heights), hash));
    }
    hash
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
    fn bytes_raw(&mut self, b: &[u8]) {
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
    fn bytes(&mut self, b: &[u8]) {
        self.u64(b.len() as u64);
        self.bytes_raw(b);
    }
    /// Plain-data slices only (arrays of numbers with no padding bytes).
    fn pod<T: bytemuck::Pod>(&mut self, s: &[T]) {
        self.bytes(bytemuck::cast_slice(s));
    }
    /// O(1)-bounded hash for large plain-data slices: hashes pointer and length plus all elements
    /// when `len <= 32`, or first, last, and 16 evenly spaced interior elements when `len > 32`
    /// so in-place mutations are detected without scanning large buffers every frame.
    fn pod_sampled<T: bytemuck::Pod>(&mut self, s: &[T]) {
        let len = s.len();
        self.u64(s.as_ptr() as usize as u64);
        self.u64(len as u64);
        if len <= 32 {
            self.pod(s);
            return;
        }
        self.bytes_raw(bytemuck::bytes_of(&s[0]));
        self.bytes_raw(bytemuck::bytes_of(&s[len - 1]));
        const SAMPLES: usize = 16;
        let span = (len - 1) as u64;
        for i in 1..=SAMPLES {
            let idx = ((i as u64 * span) / (SAMPLES as u64 + 1)) as usize;
            self.bytes_raw(bytemuck::bytes_of(&s[idx]));
        }
    }
    fn colors(&mut self, cs: &[Color32]) {
        self.u64(cs.len() as u64);
        for c in cs {
            self.color(*c);
        }
    }
    fn str(&mut self, s: &str) {
        self.bytes(s.as_bytes());
    }
    fn anchor(&mut self, a: &Anchor) {
        self.u64(a.body as u64);
        self.pod(&a.local);
    }
    fn color(&mut self, c: Color32) {
        self.u64(u32::from_le_bytes(c.to_array()) as u64);
    }
    fn visual(&mut self, v: &Visual, surf_hashes: &mut HashMap<usize, (Weak<TriSurf>, u64)>) {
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
                        let h = if let Some((w, h)) = surf_hashes.get(&p)
                            && w.strong_count() > 0
                        {
                            *h
                        } else {
                            let mut kh = KeyHasher { h: 0x517C_C1B7_2722_0A95, seen: HashSet::new() };
                            kh.pod(&s.verts);
                            kh.pod(&s.tris);
                            let h = kh.h;
                            if surf_hashes.len() > 256 {
                                surf_hashes.retain(|_, (w, _)| w.strong_count() > 0);
                            }
                            surf_hashes.insert(p, (Arc::downgrade(s), h));
                            h
                        };
                        self.u64(h);
                    }
                }
            }
            Visual::Floor { height, size } => {
                self.u64(2);
                self.f64(*height);
                self.f64(*size);
            }
            Visual::Mesh {
                comp,
                src,
                nodes,
                tris,
                tri_elem,
                lines,
                color,
                name,
                stress,
                scalar,
                efield,
                line_radius,
            } => {
                self.u64(3);
                self.f32(*line_radius);
                self.u64(*comp as u64);
                self.u64(match src {
                    NodeSrc::Global => u64::MAX,
                    NodeSrc::Mp(m) => *m as u64,
                });
                self.u64(Arc::as_ptr(nodes) as usize as u64);
                self.u64(Arc::as_ptr(tris) as usize as u64);
                self.u64(Arc::as_ptr(tri_elem) as usize as u64);
                self.u64(Arc::as_ptr(lines) as usize as u64);
                self.u64(cached_mesh_hash(nodes, tris, tri_elem, lines));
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
                self.u64(
                    glyph.kind as u64
                        | (glyph.internal as u64) << 8
                        | (glyph.body_frame as u64) << 9
                        | (glyph.herringbone as u64) << 10,
                );
                self.f64(glyph.pitch);
                self.f64(glyph.pressure_angle_deg);
                self.f64(glyph.helix_angle_deg);
                self.f64(glyph.face_width);
                self.pod(&glyph.profile_shift);
                self.f64(glyph.backlash);
                self.u64(*comp as u64);
                self.str(name);
            }
            Visual::GearMesh { body, comp, surf, color, name } => {
                self.u64(11);
                self.u64(*body as u64);
                self.u64(*comp as u64);
                self.pod(color);
                self.str(name);
                let p = Arc::as_ptr(surf) as usize;
                self.u64(p as u64);
                if self.seen.insert(p) {
                    let h = if let Some((w, h)) = surf_hashes.get(&p)
                        && w.strong_count() > 0
                    {
                        *h
                    } else {
                        let mut kh = KeyHasher { h: 0x517C_C1B7_2722_0A95, seen: HashSet::new() };
                        kh.pod(&surf.verts);
                        kh.pod(&surf.tris);
                        let h = kh.h;
                        if surf_hashes.len() > 256 {
                            surf_hashes.retain(|_, (w, _)| w.strong_count() > 0);
                        }
                        surf_hashes.insert(p, (Arc::downgrade(surf), h));
                        h
                    };
                    self.u64(h);
                }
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
                self.u64(Arc::as_ptr(heights) as usize as u64);
                self.u64(cached_terrain_hash(heights));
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
    fn snapshot(&mut self, s: &Snapshot, soil_hashes: &mut HashMap<usize, (Weak<Vec<f32>>, u64)>) {
        self.f64(s.t);
        self.pod_sampled(&s.bodies);
        self.pod_sampled(&s.nodes);
        self.u64(s.mp.len() as u64);
        for m in &s.mp {
            self.pod_sampled(m);
        }
        self.pod_sampled(&s.field);
        self.u64(s.stress.len() as u64);
        for m in &s.stress {
            self.pod_sampled(m);
        }
        self.u64(s.efield.len() as u64);
        for m in &s.efield {
            self.pod_sampled(m);
        }
        self.u64(s.plastic.len() as u64);
        for m in &s.plastic {
            self.pod_sampled(m);
        }
        self.u64(s.particles.len() as u64);
        for m in &s.particles {
            self.pod_sampled(m);
        }
        self.pod_sampled(&s.scalars);
        self.u64(s.soil.len() as u64);
        for tiles in &s.soil {
            self.u64(tiles.len() as u64);
            for t in tiles {
                self.u64(t.i as u64);
                self.u64(t.j as u64);
                let p = Arc::as_ptr(&t.h) as usize;
                self.u64(p as u64);
                if self.seen.insert(p) {
                    let h = if let Some((w, h)) = soil_hashes.get(&p)
                        && w.strong_count() > 0
                    {
                        *h
                    } else {
                        let mut kh = KeyHasher { h: 0x517C_C1B7_2722_0A95, seen: HashSet::new() };
                        kh.pod(t.h.as_slice());
                        let h = kh.h;
                        if soil_hashes.len() > 2048 {
                            soil_hashes.retain(|_, (w, _)| w.strong_count() > 0);
                        }
                        soil_hashes.insert(p, (Arc::downgrade(&t.h), h));
                        h
                    };
                    self.u64(h);
                }
            }
        }
    }
}

impl View3D {
    /// Evaluates any of the 7 built-in scientific colormaps at normalized `t in [0, 1]`.
    pub fn eval_colormap(c: omp::colormap::Colormap, t: f32) -> Color32 {
        let [r, g, b] = omp::colormap::eval_rgb(c, t as f64);
        Color32::from_rgb(r, g, b)
    }

    /// Maps a 7-variant [`omp::colormap::Colormap`] to the closest [`wbm::render::Colormap`] for
    /// downstream renderers that accept `Option<wbm::render::Colormap>`.
    pub fn map_to_wbm(c: omp::colormap::Colormap) -> Option<wbm::render::Colormap> {
        match c {
            omp::colormap::Colormap::Default => None,
            omp::colormap::Colormap::Diverging | omp::colormap::Colormap::Coolwarm => {
                Some(wbm::render::Colormap::Diverging)
            }
            omp::colormap::Colormap::Viridis | omp::colormap::Colormap::Plasma => Some(wbm::render::Colormap::Viridis),
            omp::colormap::Colormap::Turbo => Some(wbm::render::Colormap::Turbo),
            omp::colormap::Colormap::Phase => Some(wbm::render::Colormap::Phase),
        }
    }

    /// Sets the active colormap across all 7 built-in scientific colormaps and synchronizes `self.cmap`.
    pub fn set_colormap(&mut self, c: omp::colormap::Colormap) {
        self.colormap = c;
        let w = Self::map_to_wbm(c);
        self.cmap = w;
        self.last_wbm_cmap = w;
    }

    /// Effective 7-variant colormap (honors external callers that write directly to `self.cmap`).
    pub fn effective_colormap(&self) -> omp::colormap::Colormap {
        if self.cmap != self.last_wbm_cmap {
            omp::colormap::Colormap::from(self.cmap)
        } else {
            self.colormap
        }
    }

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
                    Some(omp::model::Value::Text(s) | omp::model::Value::Choice(s)) if !s.trim().is_empty() => {
                        Some(s.as_str())
                    }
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

    /// Screen rectangle occupied by the top-left render preset + View/Persp controls bar, or `None` when hidden.
    pub fn live_ui_rect(&self, rect: Rect) -> Option<Rect> {
        let show_render = self.live_ui && view3d_gpu::available() && rect.width() > 220.0;
        let show_nav_vp = rect.width() > 220.0;
        if !show_render && !show_nav_vp {
            return None;
        }
        if let Some(r) = self.live_ui_rect
            && rect.intersects(r)
        {
            return Some(r);
        }
        let est_w: f32 = if show_render && show_nav_vp {
            276.0
        } else if show_render {
            164.0
        } else {
            112.0
        };
        let w = est_w.min(rect.width() - 16.0);
        Some(Rect::from_min_max(
            Pos2::new(rect.left() + 8.0, rect.top() + 8.0),
            Pos2::new(rect.left() + 8.0 + w, rect.top() + 40.0),
        ))
    }

    /// Applies the choices made in the popover of the legend `label`.
    fn apply_legend_edit(&mut self, ctx: &egui::Context, label: &str, edit: LegendEdit) {
        if let Some(range) = edit.range {
            match range {
                Some(pair) => {
                    self.legend_ranges.insert(label.to_string(), pair);
                }
                None => {
                    self.legend_ranges.remove(label);
                }
            }
            ctx.request_repaint();
        }
        if let Some(c) = edit.cmap {
            self.set_colormap(c);
            self.colormap_manual = true;
            ctx.request_repaint();
        }
        if let Some(pos) = edit.pos {
            theme::update_prefs(ctx, |p| p.legend_pos = pos);
        }
    }

    /// Whether `p` lies over any rendered colorbar legend card or collapsed side tab.
    pub fn over_legend(&self, p: Pos2) -> bool {
        self.legend_rects.iter().any(|r| r.contains(p))
    }

    /// Screen rectangle of the viewport from the most recently rendered frame.
    pub fn last_rect(&self) -> Option<Rect> {
        self.frame.as_ref().map(|f| f.cam.view)
    }

    /// Intersects the camera ray through screen position `ptr` against a triangulated world-space
    /// surface mesh (`verts`, `tris`), returning `(tri_idx, world_hit, [w0, w1, w2], t)` for the
    /// closest hit. Works identically in Raster, Enhanced, and Path Traced modes.
    pub fn pick_surface_mesh(
        &self,
        ptr: Pos2,
        verts: &[[f64; 3]],
        tris: &[[u32; 3]],
    ) -> Option<(usize, [f64; 3], [f64; 3], f64)> {
        let cam = &self.frame.as_ref()?.cam;
        if !cam.view.contains(ptr) || verts.is_empty() || tris.is_empty() {
            return None;
        }
        let dx = (ptr.x - cam.c.x) as f64;
        let dy = (cam.c.y - ptr.y) as f64;
        let (orig, dir) = if cam.ortho {
            let inv = 1.0 / cam.ortho_scale.max(1e-12);
            (add(cam.eye, add(scale(cam.r, dx * inv), scale(cam.u, dy * inv))), cam.f)
        } else {
            let inv_f = 1.0 / cam.focal.max(1e-12);
            (cam.eye, norm(add(cam.f, add(scale(cam.r, dx * inv_f), scale(cam.u, dy * inv_f)))))
        };
        let mut best: Option<(usize, [f64; 3], [f64; 3], f64)> = None;
        for (ti, &[i0, i1, i2]) in tris.iter().enumerate() {
            let (Some(&v0), Some(&v1), Some(&v2)) =
                (verts.get(i0 as usize), verts.get(i1 as usize), verts.get(i2 as usize))
            else {
                continue;
            };
            let e1 = sub(v1, v0);
            let e2 = sub(v2, v0);
            let pvec = cross(dir, e2);
            let det = dot(e1, pvec);
            if det.abs() < 1e-12 {
                continue;
            }
            let inv_det = 1.0 / det;
            let tvec = sub(orig, v0);
            let u = dot(tvec, pvec) * inv_det;
            if !(0.0..=1.0).contains(&u) {
                continue;
            }
            let qvec = cross(tvec, e1);
            let v = dot(dir, qvec) * inv_det;
            if v < 0.0 || u + v > 1.0 {
                continue;
            }
            let t = dot(e2, qvec) * inv_det;
            if t > 1e-9 && best.as_ref().is_none_or(|b| t < b.3) {
                let w0 = 1.0 - u - v;
                let hit = add(orig, scale(dir, t));
                best = Some((ti, hit, [w0, u, v], t));
            }
        }
        best
    }

    /// Camera mode menu: fixed, following the whole model, or following one part.
    pub fn follow_menu(&mut self, ui: &mut egui::Ui, salt: &str, visuals: &[Visual]) {
        let mut parts: Vec<(u32, String)> = vec![];
        let mut seen: HashSet<u32> = HashSet::new();
        for v in visuals {
            let (comp, name) = match v {
                Visual::Body { comp, name, .. }
                | Visual::GearMesh { comp, name, .. }
                | Visual::Mesh { comp, name, .. }
                | Visual::Particles { comp, name, .. } => (*comp, name),
                _ => continue,
            };
            if !name.is_empty() && seen.insert(comp) {
                parts.push((comp, name.clone()));
            }
        }
        let cur = match (self.follow, self.track) {
            (false, _) => "fixed".to_string(),
            (true, None) => "whole model".to_string(),
            (true, Some(c)) => {
                parts.iter().find(|p| p.0 == c).map(|p| p.1.clone()).unwrap_or_else(|| "whole model".into())
            }
        };
        let combo_w = ui.available_width().clamp(72.0, 130.0);
        egui::ComboBox::from_id_salt(salt).selected_text(format!("camera: {cur}")).width(combo_w).show_ui(ui, |ui| {
            if ui.selectable_label(!self.follow, "fixed").on_hover_text("The camera stays where it is").clicked() {
                self.follow = false;
            }
            if ui
                .selectable_label(self.follow && self.track.is_none(), "follow whole model")
                .on_hover_text("Keep the camera centered on the model")
                .clicked()
            {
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

    /// True when `v` has been hidden in the Animation viewer's Parts tree.
    pub fn is_part_hidden(&self, v: &Visual) -> bool {
        !self.hidden_parts.is_empty() && self.hidden_parts.contains(&part_key(v))
    }

    /// Fits the camera to a bounding box.
    pub fn fit_box(&mut self, lo: [f64; 3], hi: [f64; 3]) {
        self.target = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
        self.dist = dot(sub(hi, lo), sub(hi, lo)).sqrt().max(1e-4) * 1.6;
        self.fitted = true;
        self.user_panned = false;
        self.follow_anchor = None;
    }

    pub fn fit(&mut self, visuals: &[Visual], snap: &Snapshot) {
        let base = omp::render::scene::bbox_with(visuals, snap, None, None, None);
        let (lo, hi) = expand_bbox_for_1d_meshes(visuals, snap, base).unwrap_or_else(|| bbox(visuals, snap));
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
            sphere_batches: &o.sphere_batches,
            cad_preview: o.cad_preview,
            paint: o.paint,
            mag_3d: o.mag_3d,
            mag_3d_frame: o.mag_3d_frame,
            mag_3d_phase: o.mag_3d_phase,
        }
    }

    /// Extracts the world-space render scene with enhanced handling for:
    /// - `Visual::Mesh` with `NodeSrc::Mp` and `scalar = true` (per-vertex `p[3]` scalar colormapping
    ///   for `vbd_body` displacement or `spatial_tendon` tension without requiring thermal `has_t`),
    /// - 1D cable/tendon `Visual::Mesh` (`tris.is_empty() && !lines.is_empty() && line_radius > 0`)
    ///   rendered as smooth-shaded graded 3D tubes with spherical capsule joint caps,
    /// - `Visual::Particles` (`mpm_domain`) color-mapped by displacement `||p(t) - p(0)||` (or
    ///   elevation `z` when particle counts differ) when `Field::Displacement` and `o.reference` are active.
    ///
    /// Existing thermal `fe_solid` (`NodeSrc::Mp`, `scalar = false`, non-empty `tris`) visuals pass
    /// through `RenderScene::extract` unchanged.
    fn extract_render_scene(
        &self,
        cam: &Cam,
        visuals: &[Visual],
        snap: &Snapshot,
        reference: &Snapshot,
        o: &DrawOpts,
        dark: bool,
    ) -> RenderScene {
        self.extract_render_scene_with_bounds(cam, visuals, snap, reference, o, dark, None)
    }

    fn extract_render_scene_with_bounds(
        &self,
        cam: &Cam,
        visuals: &[Visual],
        snap: &Snapshot,
        reference: &Snapshot,
        o: &DrawOpts,
        dark: bool,
        extra_bounds: Option<([f64; 3], [f64; 3])>,
    ) -> RenderScene {
        let visible_buf: Vec<Visual>;
        let hidden_full_bounds = if !self.hidden_parts.is_empty() {
            let b = extra_bounds.or_else(|| bbox_opts_valid(visuals, reference, o));
            visible_buf = visuals.iter().filter(|v| !self.is_part_hidden(v)).cloned().collect();
            b
        } else {
            visible_buf = Vec::new();
            extra_bounds
        };
        let visuals: &[Visual] = if !self.hidden_parts.is_empty() { &visible_buf } else { visuals };
        let particle_field_active = self.field == Field::Displacement && o.reference.is_some();
        let intercept = |v: &Visual| -> bool {
            match v {
                Visual::Mesh { src, tris, lines, scalar, line_radius, .. } => {
                    let mp_scalar = matches!(src, NodeSrc::Mp(_)) && *scalar;
                    let tube_1d = tris.is_empty() && !lines.is_empty() && *line_radius > 0.0;
                    mp_scalar || tube_1d
                }
                Visual::Particles { .. } => particle_field_active,
                _ => false,
            }
        };
        let lod = self.live.preset == LivePreset::Raster;
        let has_custom = visuals.iter().any(intercept);
        if !has_custom {
            let mut so = self.scene_opts(o, reference, dark);
            if hidden_full_bounds.is_some() {
                so.bounds = hidden_full_bounds.or(so.bounds);
            }
            return RenderScene::extract(visuals, snap, &so, cam, lod, &self.scene_cache);
        }

        // Keep full scene bounds (including intercepted & hidden visuals) so ground grid sizing stays identical
        let full_bounds = hidden_full_bounds.or_else(|| bbox_opts_valid(visuals, reference, o));
        let pass_visuals: Vec<Visual> = visuals.iter().filter(|v| !intercept(v)).cloned().collect();
        let mut so = self.scene_opts(o, reference, dark);
        so.bounds = full_bounds;
        let mut rs = RenderScene::extract(&pass_visuals, snap, &so, cam, lod, &self.scene_cache);

        let eff_cm = self.effective_colormap();
        let cm = |t: f32| Self::eval_colormap(eff_cm, t);
        let tc = if dark { Color32::WHITE } else { Color32::BLACK };
        let highlight: HashSet<u32> = o.highlight.iter().copied().collect();
        let fixed: HashMap<u32, Color32> = o.comp_colors.iter().copied().collect();

        // Global displacement range across FE/MP nodes (matches omp::render::scene)
        let mut dmax: f32 = 1e-12;
        for (a, b) in snap.nodes.iter().zip(reference.nodes.iter()) {
            dmax = dmax.max(((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt());
        }
        for (ma, mb) in snap.mp.iter().zip(reference.mp.iter()) {
            for (a, b) in ma.iter().zip(mb.iter()) {
                dmax = dmax.max(((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt());
            }
        }

        // Scalar p[3] range across all `NodeSrc::Mp` meshes with `scalar == true`
        let mut mp_slo = f32::INFINITY;
        let mut mp_shi = f32::NEG_INFINITY;
        let mut mp_scalar_1d_only = true;
        let mut any_mp_scalar = false;
        for v in visuals {
            if let Visual::Mesh { src: NodeSrc::Mp(m), tris, scalar: true, .. } = v {
                any_mp_scalar = true;
                if !tris.is_empty() {
                    mp_scalar_1d_only = false;
                }
                if let Some(pts) = snap.mp.get(*m) {
                    for p in pts {
                        if p[3].is_finite() {
                            mp_slo = mp_slo.min(p[3]);
                            mp_shi = mp_shi.max(p[3]);
                        }
                    }
                }
            }
        }
        // Uniform positive tension (e.g. frictionless tendon): anchor lower bound at 0 so color is well-defined
        if mp_slo.is_finite() && mp_shi.is_finite() && (mp_shi - mp_slo) <= 1e-12 && mp_shi > 0.0 && mp_slo >= 0.0 {
            mp_slo = 0.0;
        }
        let has_mp_scalar_range = any_mp_scalar && mp_slo.is_finite() && mp_shi.is_finite() && mp_shi > mp_slo + 1e-12;
        let has_t = snap.mp.iter().flatten().any(|p| p[3] != 0.0);

        // Append intercepted `Visual::Mesh` visuals (NodeSrc::Mp scalar=true and/or 1D capsule tubes)
        for v in visuals {
            let Visual::Mesh { comp, src, nodes, tris, lines, color, name, scalar, line_radius, .. } = v else {
                continue;
            };
            let mp_scalar = matches!(src, NodeSrc::Mp(_)) && *scalar;
            let tube_1d = tris.is_empty() && !lines.is_empty() && *line_radius > 0.0;
            if !(mp_scalar || tube_1d) {
                continue;
            }
            let fc = fixed.get(comp).copied();
            let hl = highlight.contains(comp);
            let mesh_app = if fc.is_some() || hl { None } else { self.comp_appearances.get(comp) };
            let base = if hl {
                theme::vp_select(dark)
            } else if let Some(c) = fc {
                c
            } else if let Some(a) = mesh_app {
                let alpha = ((a.opacity.clamp(0.05, 1.0) * 255.0).round() as u8).min(a.color[3].max(13));
                Color32::from_rgba_unmultiplied(a.color[0], a.color[1], a.color[2], alpha)
            } else {
                Color32::from_rgb(color[0], color[1], color[2])
            };
            let mat = mesh_app.map(|a| (a.metallic, a.roughness));

            let n_verts = if !nodes.is_empty() {
                nodes.len()
            } else if let NodeSrc::Mp(m) = *src {
                snap.mp.get(m).map_or(0, Vec::len)
            } else {
                0
            };
            if n_verts == 0 {
                continue;
            }
            let id_of = |k: u32| -> usize {
                if nodes.is_empty() { k as usize } else { nodes.get(k as usize).copied().unwrap_or(0).max(0) as usize }
            };
            let pos_at = |s: &Snapshot, k: u32| -> [f64; 3] {
                if nodes.is_empty() {
                    match *src {
                        NodeSrc::Mp(m) => {
                            s.mp.get(m)
                                .and_then(|v| v.get(k as usize))
                                .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
                                .unwrap_or([0.0; 3])
                        }
                        NodeSrc::Global => {
                            s.nodes.get(k as usize).map(|p| [p[0] as f64, p[1] as f64, p[2] as f64]).unwrap_or([0.0; 3])
                        }
                    }
                } else {
                    mesh_node(s, *src, nodes, k)
                }
            };
            let pos: Vec<[f64; 3]> = (0..n_verts).map(|k| pos_at(snap, k as u32)).collect();
            let mid_p = pos[n_verts / 2];
            if cam.p(mid_p).is_some() {
                rs.anchors.push((*comp, mid_p));
                if self.show_names && !name.is_empty() {
                    rs.labels.push((mid_p, name.clone(), tc));
                }
            }

            let disp_of = |k: u32| -> f32 {
                let a = pos[k as usize];
                let b0 = pos_at(reference, k);
                (((a[0] - b0[0]).powi(2) + (a[1] - b0[1]).powi(2) + (a[2] - b0[2]).powi(2)).sqrt()) as f32
            };
            let p3_of = |k: u32| -> Option<f32> {
                match *src {
                    NodeSrc::Mp(m) => {
                        snap.mp.get(m).and_then(|v| v.get(id_of(k))).map(|p| p[3]).filter(|x| x.is_finite())
                    }
                    NodeSrc::Global if *scalar => snap.field.get(id_of(k)).copied().filter(|x| x.is_finite()),
                    _ => None,
                }
            };
            let ext_val = |k: u32| -> Option<f32> {
                let nv = o.values?;
                let v = match *src {
                    NodeSrc::Global => nv.global.get(id_of(k)).copied(),
                    NodeSrc::Mp(m) => nv.mp.get(m).and_then(|x| x.get(id_of(k))).copied(),
                }?;
                v.is_finite().then_some(v)
            };
            let ext_t = |val: f32| -> f32 {
                let (lo, hi) = o.values.map(|n| n.range).unwrap_or((0.0, 1.0));
                ((val - lo) / (hi - lo).max(1e-30)).clamp(0.0, 1.0)
            };

            let vcolt = |k: u32| -> (Color32, f32) {
                if hl || fc.is_some() {
                    return (base, f32::NAN);
                }
                if o.values.is_some() {
                    return ext_val(k)
                        .map(|val| {
                            let t = ext_t(val);
                            (cm(t), t)
                        })
                        .unwrap_or((base, f32::NAN));
                }
                match self.field {
                    Field::Scalar if mp_scalar && has_mp_scalar_range => {
                        let t = ((p3_of(k).unwrap_or(mp_slo) - mp_slo) / (mp_shi - mp_slo)).clamp(0.0, 1.0);
                        (cm(t), t)
                    }
                    Field::Displacement if mp_scalar && has_mp_scalar_range => {
                        let t = ((p3_of(k).unwrap_or(mp_slo) - mp_slo) / (mp_shi - mp_slo)).clamp(0.0, 1.0);
                        (cm(t), t)
                    }
                    Field::Displacement => {
                        let t = (disp_of(k) / dmax).clamp(0.0, 1.0);
                        (cm(t), t)
                    }
                    Field::Temperature if matches!(src, NodeSrc::Mp(_)) && has_t => {
                        let t = ((p3_of(k).unwrap_or(o.t_range.0) - o.t_range.0)
                            / (o.t_range.1 - o.t_range.0).max(1e-9))
                        .clamp(0.0, 1.0);
                        (cm(t), t)
                    }
                    _ => (base, f32::NAN),
                }
            };

            // Update field legend for intercepted meshes
            if o.values.is_none() && fc.is_none() && !hl {
                match self.field {
                    Field::Scalar if mp_scalar && has_mp_scalar_range => {
                        rs.legend = Some(("\u{1}field", mp_slo, mp_shi));
                    }
                    Field::Displacement if mp_scalar && has_mp_scalar_range => {
                        if rs.legend.is_none() {
                            let lab = if mp_scalar_1d_only {
                                if o.field_label.is_empty() { "tension / scalar" } else { "\u{1}field" }
                            } else {
                                "|u| [m]"
                            };
                            rs.legend = Some((lab, mp_slo, mp_shi));
                        }
                    }
                    Field::Displacement => {
                        rs.legend.get_or_insert(("|u| [m]", 0.0, dmax));
                    }
                    Field::Temperature if matches!(src, NodeSrc::Mp(_)) && has_t => {
                        rs.legend = Some(("T [K]", o.t_range.0, o.t_range.1));
                    }
                    _ => {}
                }
            }

            // Smooth-shaded triangles (e.g., VBD cloth / soft tet surface with scalar=true)
            if !tris.is_empty() {
                let cn = corner_normals(&pos, tris.as_slice());
                let blend = self.field == Field::None && o.values.is_none() && base.a() < 255;
                rs.tris.reserve(tris.len());
                for (ti, t) in tris.iter().enumerate() {
                    if t.iter().any(|&k| k as usize >= pos.len()) {
                        continue;
                    }
                    let vw = t.map(|k| pos[k as usize]);
                    let cv = t.map(vcolt);
                    rs.tris.push(WorldTri {
                        v: vw,
                        n: cn[ti],
                        col: cv.map(|c| c.0),
                        val: cv.map(|c| c.1),
                        mat,
                        comp: *comp,
                        shade: true,
                        raw: false,
                        blend,
                        look: u32::MAX,
                        tex: u32::MAX,
                        no_shadow: false,
                    });
                }
                for l in lines.iter() {
                    let (Some(&a), Some(&bb)) = (pos.get(l[0] as usize), pos.get(l[1] as usize)) else { continue };
                    rs.segs.push(WorldSeg {
                        a,
                        b: bb,
                        half: 0.5,
                        rgba: Color32::from_black_alpha(90).to_srgba_unmultiplied(),
                        id: u32::MAX,
                    });
                }
            } else if !lines.is_empty() {
                // 1D mesh (VBD CableRod, spatial_tendon): smooth graded 3D tubes + capsule joint caps
                let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                for p in &pos {
                    for k in 0..3 {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
                let d = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
                let span = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                let rw = *line_radius as f64;
                let draw_tube = *line_radius > 0.0 && span.is_finite() && span > 1e-9 && rw <= 0.35 * span;

                let vcols: Vec<(Color32, f32)> = (0..n_verts).map(|k| vcolt(k as u32)).collect();
                let mut tube_verts: Vec<bool> = if draw_tube { vec![false; n_verts] } else { vec![] };

                for l in lines.iter() {
                    let (ia, ib) = (l[0] as usize, l[1] as usize);
                    let (Some(&a), Some(&bb)) = (pos.get(ia), pos.get(ib)) else { continue };
                    let (ca, va) = vcols[ia];
                    let (cb, vb) = vcols[ib];
                    if draw_tube {
                        let mid = [(a[0] + bb[0]) * 0.5, (a[1] + bb[1]) * 0.5, (a[2] + bb[2]) * 0.5];
                        let zc = cam.depth(mid);
                        let px = if cam.ortho {
                            rw * cam.ortho_scale
                        } else if zc > rw {
                            rw / zc * cam.focal
                        } else {
                            f64::INFINITY
                        };
                        if px > 0.75 {
                            append_graded_tube(&mut rs, a, bb, rw, ca, cb, va, vb, *comp, mat, 10);
                            tube_verts[ia] = true;
                            tube_verts[ib] = true;
                            continue;
                        }
                    }
                    let [r0, g0, b0, a0] = ca.to_srgba_unmultiplied();
                    let [r1, g1, b1, a1] = cb.to_srgba_unmultiplied();
                    let rgba = [
                        ((r0 as u16 + r1 as u16) / 2) as u8,
                        ((g0 as u16 + g1 as u16) / 2) as u8,
                        ((b0 as u16 + b1 as u16) / 2) as u8,
                        ((a0 as u16 + a1 as u16) / 2) as u8,
                    ];
                    rs.segs.push(WorldSeg { a, b: bb, half: 2.0, rgba, id: *comp });
                }
                if draw_tube {
                    for (vi, &used) in tube_verts.iter().enumerate() {
                        if used {
                            append_sphere_or_octahedron(&mut rs, cam, true, pos[vi], rw, vcols[vi].0, *comp);
                        }
                    }
                }
            }
        }

        // Append intercepted `Visual::Particles` (mpm_domain) colored by ||p(t) - p(0)|| or elevation z
        if particle_field_active {
            // Pass 1: global displacement / elevation ranges across particle clouds
            let mut p_dmax: f32 = 0.0;
            let mut p_zlo: f32 = f32::INFINITY;
            let mut p_zhi: f32 = f32::NEG_INFINITY;
            let mut any_disp_cloud = false;
            let mut any_elev_cloud = false;
            for v in visuals {
                let Visual::Particles { comp, cloud, .. } = v else { continue };
                if highlight.contains(comp) || fixed.contains_key(comp) {
                    continue;
                }
                let pts = snap.particles.get(*cloud).map(|x| x.as_slice()).unwrap_or(&[]);
                if pts.is_empty() {
                    continue;
                }
                let ref_pts = reference.particles.get(*cloud).map(|x| x.as_slice());
                if let Some(rp) = ref_pts
                    && rp.len() == pts.len()
                {
                    any_disp_cloud = true;
                    for (q, q0) in pts.iter().zip(rp.iter()) {
                        let d = ((q[0] - q0[0]).powi(2) + (q[1] - q0[1]).powi(2) + (q[2] - q0[2]).powi(2)).sqrt();
                        if d.is_finite() {
                            p_dmax = p_dmax.max(d);
                        }
                    }
                } else {
                    any_elev_cloud = true;
                    for q in pts {
                        if q[2].is_finite() {
                            p_zlo = p_zlo.min(q[2]);
                            p_zhi = p_zhi.max(q[2]);
                        }
                    }
                }
            }

            // Unify displacement legend with any existing |u| legend in the scene
            let eff_dmax = if let Some(("|u| [m]", _, old_hi)) = rs.legend { old_hi.max(p_dmax) } else { p_dmax };
            if any_disp_cloud && eff_dmax > 1e-9 {
                if let Some(("|u| [m]", lo, hi)) = &mut rs.legend {
                    *lo = 0.0;
                    *hi = eff_dmax;
                } else if rs.legend.is_none() {
                    rs.legend = Some(("|u| [m]", 0.0, eff_dmax));
                }
            } else if any_elev_cloud && p_zlo.is_finite() && p_zhi > p_zlo + 1e-9 && rs.legend.is_none() {
                rs.legend = Some(("z [m]", p_zlo, p_zhi));
            }

            // Pass 2: emit analytic spheres (or near-plane octahedra) with mapped colors
            for v in visuals {
                let Visual::Particles { comp, cloud, radius, color, name } = v else { continue };
                let pts = snap.particles.get(*cloud).map(|x| x.as_slice()).unwrap_or(&[]);
                if pts.is_empty() {
                    continue;
                }
                let r = radius.max(1e-9);
                let base_col = if highlight.contains(comp) {
                    theme::vp_select(dark)
                } else if let Some(&fc) = fixed.get(comp) {
                    fc
                } else {
                    Color32::from_rgb(color[0], color[1], color[2])
                };
                let override_col = highlight.contains(comp) || fixed.contains_key(comp);
                let ref_pts = reference.particles.get(*cloud).map(|x| x.as_slice());
                let use_disp = !override_col && ref_pts.is_some_and(|rp| rp.len() == pts.len()) && eff_dmax > 1e-9;
                let use_elev = !override_col
                    && !ref_pts.is_some_and(|rp| rp.len() == pts.len())
                    && p_zlo.is_finite()
                    && p_zhi > p_zlo + 1e-9;

                rs.spheres.reserve(pts.len());
                if use_disp {
                    let rp = ref_pts.unwrap();
                    let inv = 1.0 / eff_dmax;
                    for (q, q0) in pts.iter().zip(rp.iter()) {
                        let d = ((q[0] - q0[0]).powi(2) + (q[1] - q0[1]).powi(2) + (q[2] - q0[2]).powi(2)).sqrt();
                        let col = cm((d * inv).clamp(0.0, 1.0));
                        append_sphere_or_octahedron(
                            &mut rs,
                            cam,
                            true,
                            [q[0] as f64, q[1] as f64, q[2] as f64],
                            r,
                            col,
                            *comp,
                        );
                    }
                } else if use_elev {
                    let inv = 1.0 / (p_zhi - p_zlo);
                    for q in pts {
                        let col = cm(((q[2] - p_zlo) * inv).clamp(0.0, 1.0));
                        append_sphere_or_octahedron(
                            &mut rs,
                            cam,
                            true,
                            [q[0] as f64, q[1] as f64, q[2] as f64],
                            r,
                            col,
                            *comp,
                        );
                    }
                } else {
                    for q in pts {
                        append_sphere_or_octahedron(
                            &mut rs,
                            cam,
                            true,
                            [q[0] as f64, q[1] as f64, q[2] as f64],
                            r,
                            base_col,
                            *comp,
                        );
                    }
                }
                if self.show_names && !name.is_empty() {
                    let q = pts[0];
                    let p = [q[0] as f64, q[1] as f64, q[2] as f64];
                    if cam.p(p).is_some() {
                        rs.labels.push((p, name.clone(), tc));
                    }
                }
            }
        }

        rs
    }

    /// Builds the projected scene (triangles, spheres, line segments, labels) and the field legend.
    fn build_scene<'c>(
        &self,
        cam: &'c Cam,
        visuals: &[Visual],
        snap: &Snapshot,
        reference: &Snapshot,
        o: &DrawOpts,
        dark: bool,
    ) -> (Scene<'c>, Option<(&'static str, f32, f32)>) {
        let rs = self.extract_render_scene(cam, visuals, snap, reference, o, dark);
        (project(&rs, cam), rs.legend)
    }

    /// Synchronizes the persistent GPU mesh cache (`RetainedMeshCache`) and precomputed local AABBs
    /// with `visuals`. Only uploads local static rigid-body / floor / static-terrain meshes when
    /// `visuals` actually changes — animation frames hit the O(visuals) fast path with zero uploads.
    fn sync_retained_scene(&mut self, visuals: &[Visual]) {
        let vkey = visuals_geom_key(visuals);
        if self.retained.is_synced(vkey) {
            return;
        }
        let sgen = self.retained.scene_gen.wrapping_add(1).max(1);
        self.retained.scene_gen = sgen;
        self.retained.visuals_key = vkey;
        self.retained.cache.set_scene_gen(sgen);
        self.retained.surf_guards.clear();
        self.retained.height_guards.clear();
        self.retained.body_local_aabbs.clear();
        self.retained.body_size_stubs.clear();

        let dyn_terrain_comps: HashSet<u32> = visuals
            .iter()
            .filter_map(|v| match v {
                Visual::Terrain { comp, dynamic: Some(_), .. } => Some(*comp),
                _ => None,
            })
            .collect();
        let mut seen_surfs: HashSet<usize> = HashSet::new();
        let mut seen_heights: HashSet<usize> = HashSet::new();
        let mut body_sizes: HashMap<i32, f64> = HashMap::new();
        let upload_gpu = view3d_gpu::retained_supported();

        for (idx, v) in visuals.iter().enumerate() {
            match v {
                Visual::Body { id, shape, dims, surf, .. } => {
                    if let Some(s) = surf {
                        if !s.verts.is_empty() {
                            let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                            for p in &s.verts {
                                for k in 0..3 {
                                    let val = p[k] as f64;
                                    lo[k] = lo[k].min(val);
                                    hi[k] = hi[k].max(val);
                                }
                            }
                            if lo[0].is_finite() {
                                self.retained.body_local_aabbs.insert(idx, (lo, hi));
                            }
                        }
                        let ptr = Arc::as_ptr(s) as usize;
                        if seen_surfs.insert(ptr) {
                            self.retained.surf_guards.push((ptr, Arc::downgrade(s)));
                        }
                    }
                    // Frame-invariant characteristic body size (matches omp::render::scene::compute_body_sizes)
                    if *id >= 0 {
                        let s = match *shape {
                            0 => body_box_char_size(dims[0], dims[1], dims[2]),
                            1 => 2.0 * dims[0].abs(),
                            2 => {
                                let d = 2.0 * dims[0].abs();
                                let l = dims[1].abs();
                                if d > 1e-9 && l > 1e-9 { (d * d * l).cbrt() } else { d.max(l) }
                            }
                            3 => 2.0 * body_box_char_size(dims[0], dims[1], dims[2]),
                            4 => {
                                if let Some(&(lo, hi)) = self.retained.body_local_aabbs.get(&idx) {
                                    body_box_char_size(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2])
                                } else {
                                    body_box_char_size(dims[0], dims[1], dims[2])
                                }
                            }
                            _ => 0.0,
                        };
                        if s > 1e-9 && s.is_finite() {
                            body_sizes.entry(*id).and_modify(|cur| *cur = cur.max(s)).or_insert(s);
                        }
                    }
                    if upload_gpu {
                        match *shape {
                            0 => {
                                let (verts, rad) = build_box_mesh(*dims);
                                self.retained.cache.insert_verts(sgen, idx, &verts, rad);
                            }
                            // Analytic opaque spheres stay on the instanced ray-traced sphere path;
                            // translucent or near-plane spheres are lazily cached on first need.
                            1 | 5 => {}
                            2 => {
                                let (verts, rad) = build_cylinder_mesh(*dims);
                                self.retained.cache.insert_verts(sgen, idx, &verts, rad);
                            }
                            3 => {
                                let (verts, rad) = build_ellipsoid_mesh(*dims);
                                self.retained.cache.insert_verts(sgen, idx, &verts, rad);
                            }
                            _ => {
                                if let Some(s) = surf
                                    && !s.verts.is_empty()
                                    && !s.tris.is_empty()
                                {
                                    self.retained.cache.get_or_insert_surf(sgen, idx, s, || build_trisurf_mesh(s));
                                }
                            }
                        }
                    }
                }
                Visual::GearMesh { body, surf, .. } => {
                    if !surf.verts.is_empty() {
                        let (mut lo, mut hi) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
                        for p in &surf.verts {
                            for k in 0..3 {
                                let val = p[k] as f64;
                                lo[k] = lo[k].min(val);
                                hi[k] = hi[k].max(val);
                            }
                        }
                        if lo[0].is_finite() {
                            self.retained.body_local_aabbs.insert(idx, (lo, hi));
                            if *body >= 0 {
                                let s = body_box_char_size(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
                                if s > 1e-9 && s.is_finite() {
                                    body_sizes.entry(*body).and_modify(|cur| *cur = cur.max(s)).or_insert(s);
                                }
                            }
                        }
                    }
                    let ptr = Arc::as_ptr(surf) as usize;
                    if seen_surfs.insert(ptr) {
                        self.retained.surf_guards.push((ptr, Arc::downgrade(surf)));
                    }
                    if upload_gpu && !surf.verts.is_empty() && !surf.tris.is_empty() {
                        self.retained.cache.get_or_insert_surf(sgen, idx, surf, || build_trisurf_mesh(surf));
                    }
                }
                Visual::Floor { size, .. } => {
                    if upload_gpu {
                        let (verts, rad) = build_floor_mesh(*size);
                        self.retained.cache.insert_verts(sgen, idx, &verts, rad);
                    }
                }
                Visual::Terrain { comp, dynamic: None, dx, dy, nx, ny, heights, .. } => {
                    let ptr = Arc::as_ptr(heights) as usize;
                    if seen_heights.insert(ptr) {
                        self.retained.height_guards.push((ptr, Arc::downgrade(heights)));
                    }
                    if upload_gpu
                        && !dyn_terrain_comps.contains(comp)
                        && *nx >= 2
                        && *ny >= 2
                        && heights.len() >= *nx * *ny
                    {
                        let (verts, rad) = build_static_terrain_mesh(*dx, *dy, *nx, *ny, heights);
                        self.retained.cache.insert_verts(sgen, idx, &verts, rad);
                    }
                }
                _ => {}
            }
        }

        let mut sorted_sizes: Vec<(i32, f64)> = body_sizes.into_iter().collect();
        sorted_sizes.sort_unstable_by_key(|(id, _)| *id);
        for (id, s) in sorted_sizes {
            self.retained.body_size_stubs.push(Visual::Body {
                id,
                comp: u32::MAX,
                shape: 4,
                dims: [s, s, s],
                offset: [0.0; 3],
                color: [0; 3],
                name: String::new(),
                surf: None,
            });
        }
    }

    /// O(visuals) bounding box using precomputed local AABBs for `TriSurf` rigid bodies (avoids
    /// transforming hundreds of thousands of CAD vertices on the CPU every frame).
    fn bbox_opts_valid_fast(&self, visuals: &[Visual], snap: &Snapshot, o: &DrawOpts) -> Option<([f64; 3], [f64; 3])> {
        if self.retained.body_local_aabbs.is_empty() || !self.retained.is_synced(visuals_geom_key(visuals)) {
            return bbox_opts_valid(visuals, snap, o);
        }
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut addp = |p: [f64; 3]| {
            if !p.iter().all(|v| v.is_finite()) {
                return;
            }
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        };
        if let Some((a, b)) = omp::render::scene::bbox_with(&[], snap, o.bounds, o.cad_preview, o.mag_3d) {
            addp(a);
            addp(b);
        }
        for (idx, v) in visuals.iter().enumerate() {
            let body_surf = match v {
                Visual::Body { id, surf: Some(s), .. } => Some((*id, s)),
                Visual::GearMesh { body, surf, .. } => Some((*body, surf)),
                _ => None,
            };
            if let Some((id, s)) = body_surf
                && !s.verts.is_empty()
                && let Some(&(alo, ahi)) = self.retained.body_local_aabbs.get(&idx)
            {
                if let Some(b) = usize::try_from(id).ok().and_then(|i| snap.bodies.get(i)) {
                    let pos = [b[0], b[1], b[2]];
                    let q = [b[3], b[4], b[5], b[6]];
                    for &cx in &[alo[0], ahi[0]] {
                        for &cy in &[alo[1], ahi[1]] {
                            for &cz in &[alo[2], ahi[2]] {
                                addp(add(pos, qrot(q, [cx, cy, cz])));
                            }
                        }
                    }
                }
                continue;
            }
            if let Some((a, b)) = omp::render::scene::bbox_iter_opt(std::iter::once(v), snap) {
                addp(a);
                addp(b);
            }
        }
        let b = lo[0].is_finite().then_some((lo, hi));
        expand_bbox_for_1d_meshes(visuals, snap, b)
    }

    /// Rotation-invariant bounding box of visible primary physical geometry for `"Follow whole
    /// model"` camera tracking. Every `Visual::Body` contributes a local bounding sphere centered at
    /// `pos + qrot(q, c_local)` with constant radius `r_local`, so spinning wheels/rotors/gears
    /// never cause AABB corner breathing along horizontal or vertical axes.
    fn bbox_follow_stable(&self, visuals: &[Visual], snap: &Snapshot) -> Option<([f64; 3], [f64; 3])> {
        let synced = !self.retained.body_local_aabbs.is_empty() && self.retained.is_synced(visuals_geom_key(visuals));
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut add_box = |a: [f64; 3], b: [f64; 3]| {
            if !a.iter().chain(b.iter()).all(|v| v.is_finite()) {
                return;
            }
            for k in 0..3 {
                lo[k] = lo[k].min(a[k]).min(b[k]);
                hi[k] = hi[k].max(a[k]).max(b[k]);
            }
        };
        for (idx, v) in visuals.iter().enumerate() {
            if self.is_part_hidden(v) {
                continue;
            }
            match v {
                Visual::Body { id, shape, dims, offset, surf, .. } => {
                    let Some(b) = snap.bodies.get(*id as usize) else { continue };
                    let pos = [b[0], b[1], b[2]];
                    let q = [b[3], b[4], b[5], b[6]];
                    let (c_local, r_local) = if let Some(s) = surf
                        && !s.verts.is_empty()
                    {
                        let (alo, ahi) = if synced
                            && let Some(&ab) = self.retained.body_local_aabbs.get(&idx)
                        {
                            ab
                        } else {
                            let mut slo = [f64::INFINITY; 3];
                            let mut shi = [f64::NEG_INFINITY; 3];
                            for p in &s.verts {
                                for k in 0..3 {
                                    let val = p[k] as f64;
                                    slo[k] = slo[k].min(val);
                                    shi[k] = shi[k].max(val);
                                }
                            }
                            (slo, shi)
                        };
                        let cl = [0.5 * (alo[0] + ahi[0]), 0.5 * (alo[1] + ahi[1]), 0.5 * (alo[2] + ahi[2])];
                        let dx = 0.5 * (ahi[0] - alo[0]);
                        let dy = 0.5 * (ahi[1] - alo[1]);
                        let dz = 0.5 * (ahi[2] - alo[2]);
                        (cl, (dx * dx + dy * dy + dz * dz).sqrt())
                    } else {
                        let r = match *shape {
                            0 => 0.5 * (dims[0] * dims[0] + dims[1] * dims[1] + dims[2] * dims[2]).sqrt(),
                            1 => dims[0].abs(),
                            2 => (dims[0] * dims[0] + 0.25 * dims[1] * dims[1]).sqrt(),
                            3 => dims[0].abs().max(dims[1].abs()).max(dims[2].abs()),
                            _ => 0.0,
                        };
                        (*offset, r)
                    };
                    let wc = add(pos, qrot(q, c_local));
                    let r = r_local.abs();
                    add_box([wc[0] - r, wc[1] - r, wc[2] - r], [wc[0] + r, wc[1] + r, wc[2] + r]);
                }
                Visual::GearMesh { body, surf, .. } => {
                    let Some(b) = usize::try_from(*body).ok().and_then(|i| snap.bodies.get(i)) else { continue };
                    if surf.verts.is_empty() {
                        continue;
                    }
                    let pos = [b[0], b[1], b[2]];
                    let q = [b[3], b[4], b[5], b[6]];
                    let (alo, ahi) = if synced
                        && let Some(&ab) = self.retained.body_local_aabbs.get(&idx)
                    {
                        ab
                    } else {
                        let mut slo = [f64::INFINITY; 3];
                        let mut shi = [f64::NEG_INFINITY; 3];
                        for p in &surf.verts {
                            for k in 0..3 {
                                let val = p[k] as f64;
                                slo[k] = slo[k].min(val);
                                shi[k] = shi[k].max(val);
                            }
                        }
                        (slo, shi)
                    };
                    let cl = [0.5 * (alo[0] + ahi[0]), 0.5 * (alo[1] + ahi[1]), 0.5 * (alo[2] + ahi[2])];
                    let dx = 0.5 * (ahi[0] - alo[0]);
                    let dy = 0.5 * (ahi[1] - alo[1]);
                    let dz = 0.5 * (ahi[2] - alo[2]);
                    let wc = add(pos, qrot(q, cl));
                    let r = (dx * dx + dy * dy + dz * dz).sqrt();
                    add_box([wc[0] - r, wc[1] - r, wc[2] - r], [wc[0] + r, wc[1] + r, wc[2] + r]);
                }
                Visual::Mesh { .. } | Visual::Particles { .. } | Visual::Valvetrain { .. } => {
                    if let Some((a, b)) = omp::render::scene::bbox_iter_opt(std::iter::once(v), snap) {
                        add_box(a, b);
                    }
                }
                _ => {}
            }
        }
        let b = lo[0].is_finite().then_some((lo, hi));
        expand_bbox_for_1d_meshes(visuals, snap, b)
    }

    /// Bounding box of visible primary physical geometry (`Body`, `Mesh`, `Particles`,
    /// `Valvetrain`), ignoring world-anchored joint/glyph/marker/link annotations so camera
    /// follow stays locked onto moving bodies even when an actuator or joint glyph stays pinned
    /// at the world origin or initial position.
    fn bbox_primary_fast(&self, visuals: &[Visual], snap: &Snapshot) -> Option<([f64; 3], [f64; 3])> {
        let synced = !self.retained.body_local_aabbs.is_empty() && self.retained.is_synced(visuals_geom_key(visuals));
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        let mut addp = |p: [f64; 3]| {
            if !p.iter().all(|v| v.is_finite()) {
                return;
            }
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        };
        for (idx, v) in visuals.iter().enumerate() {
            if self.is_part_hidden(v)
                || !matches!(
                    v,
                    Visual::Body { .. }
                        | Visual::GearMesh { .. }
                        | Visual::Mesh { .. }
                        | Visual::Particles { .. }
                        | Visual::Valvetrain { .. }
                )
            {
                continue;
            }
            let body_surf = match v {
                Visual::Body { id, surf: Some(s), .. } => Some((*id, s)),
                Visual::GearMesh { body, surf, .. } => Some((*body, surf)),
                _ => None,
            };
            if synced
                && let Some((id, s)) = body_surf
                && !s.verts.is_empty()
                && let Some(&(alo, ahi)) = self.retained.body_local_aabbs.get(&idx)
            {
                if let Some(b) = usize::try_from(id).ok().and_then(|i| snap.bodies.get(i)) {
                    let pos = [b[0], b[1], b[2]];
                    let q = [b[3], b[4], b[5], b[6]];
                    for &cx in &[alo[0], ahi[0]] {
                        for &cy in &[alo[1], ahi[1]] {
                            for &cz in &[alo[2], ahi[2]] {
                                addp(add(pos, qrot(q, [cx, cy, cz])));
                            }
                        }
                    }
                }
                continue;
            }
            if let Some((a, b)) = omp::render::scene::bbox_iter_opt(std::iter::once(v), snap) {
                addp(a);
                addp(b);
            }
        }
        let b = lo[0].is_finite().then_some((lo, hi));
        expand_bbox_for_1d_meshes(visuals, snap, b)
    }

    /// Fast GPU-retained scene path: builds ONLY the tiny `Vec<BodyTransform>` pose array (~1-5 KB)
    /// for static rigid bodies, floors, static terrains, and incrementally cached deformable soil
    /// tiles, bypassing CPU `RenderScene::extract` and CPU triangle projection for all cached geometry.
    /// Dynamic visuals (FEA/MPM/SPH/VBD meshes, links, joints, glyphs, particles, overlays) still run
    /// through the dynamic extraction and projection pipeline as before.
    fn build_gpu_scene_retained<'c>(
        &mut self,
        cam: &'c Cam,
        visuals: &[Visual],
        snap: &Snapshot,
        reference: &Snapshot,
        o: &DrawOpts,
        dark: bool,
    ) -> (Scene<'c>, RetainedFrame, Option<(&'static str, f32, f32)>) {
        const BODY_HL_COL: Color32 = Color32::from_rgb(255, 210, 60);
        self.sync_retained_scene(visuals);
        self.retained.frame_stamp = self.retained.frame_stamp.wrapping_add(1).max(1);
        let sgen = self.retained.scene_gen;
        let frame_stamp = self.retained.frame_stamp;

        let highlight: HashSet<u32> = o.highlight.iter().copied().collect();
        let fixed: HashMap<u32, Color32> = o.comp_colors.iter().copied().collect();
        let dyn_terrain_comps: HashSet<u32> = visuals
            .iter()
            .filter_map(|v| match v {
                Visual::Terrain { comp, dynamic: Some(_), .. } => Some(*comp),
                _ => None,
            })
            .collect();
        let tc = if dark { Color32::WHITE } else { Color32::BLACK };
        let mut named: HashSet<(u32, &str)> = HashSet::new();

        let mut rf = RetainedFrame::default();
        let mut dyn_visuals: Vec<Visual> = Vec::new();
        let mut has_joint_glyph_marker = false;
        let mut extra_spheres: Vec<WorldSphere> = Vec::new();
        let mut extra_tris: Vec<WorldTri> = Vec::new();
        let mut extra_anchors: Vec<(u32, [f64; 3])> = Vec::new();
        let mut extra_labels: Vec<([f64; 3], String, Color32)> = Vec::new();
        let mut any_soil_terrain = false;

        for (idx, v) in visuals.iter().enumerate() {
            if self.is_part_hidden(v) {
                continue;
            }
            match v {
                Visual::Body { id, comp, shape, dims, offset, color, name, .. } => {
                    let Some(b) = snap.bodies.get(*id as usize) else { continue };
                    let hl = highlight.contains(comp);
                    if o.paint.is_some_and(|pt| pt.bodies.contains(id) && !hl) {
                        dyn_visuals.push(v.clone());
                        continue;
                    }
                    let q = [b[3], b[4], b[5], b[6]];
                    let x = [b[0], b[1], b[2]];
                    let center = add(x, qrot(q, *offset));
                    let app = if fixed.contains_key(comp) || hl { None } else { self.comp_appearances.get(comp) };
                    let mut col = if let Some(a) = app {
                        let alpha = ((a.opacity.clamp(0.05, 1.0) * 255.0).round() as u8).min(a.color[3].max(13));
                        Color32::from_rgba_unmultiplied(a.color[0], a.color[1], a.color[2], alpha)
                    } else {
                        fixed.get(comp).copied().unwrap_or(Color32::from_rgb(color[0], color[1], color[2]))
                    };
                    if hl {
                        col = BODY_HL_COL;
                    }
                    let mat = app.map(|a| (a.metallic, a.roughness));

                    if cam.p(center).is_some() {
                        extra_anchors.push((*comp, center));
                    }
                    if self.show_names && !name.is_empty() && named.insert((*comp, name.as_str())) && cam.p(x).is_some()
                    {
                        extra_labels.push((x, name.clone(), tc));
                    }

                    if *shape == 1 || *shape == 5 {
                        let r = dims[0].max(1e-9);
                        let zc = cam.depth(center);
                        if zc + r < NEAR || !cam.visible(center, r) {
                            continue;
                        }
                        if col.a() == 255 && zc - r >= NEAR {
                            extra_spheres.push(WorldSphere {
                                center,
                                radius: r,
                                q,
                                colors: [col, shade_rgb_u8(col, 0.82)],
                                comp: *comp,
                                look: u32::MAX,
                            });
                            continue;
                        }
                        let mesh = if let Some(m) = self.retained.cache.get(sgen, idx) {
                            Some(m.clone())
                        } else {
                            let (verts, rad) = build_ellipsoid_mesh([r, r, r]);
                            self.retained.cache.insert_verts(sgen, idx, &verts, rad)
                        };
                        if let Some(mesh) = mesh {
                            let body_idx = rf.transforms.len() as u32;
                            rf.transforms.push(make_body_transform(sub(center, cam.eye), q, col, mat, *comp));
                            rf.draws.push(RetainedDraw {
                                mesh,
                                body_idx,
                                depth: zc as f32,
                                translucent: col.a() < 255,
                            });
                        }
                        continue;
                    }

                    if let Some(mesh) = self.retained.cache.get(sgen, idx).cloned() {
                        if !cam.visible(center, mesh.local_radius) {
                            continue;
                        }
                        let body_idx = rf.transforms.len() as u32;
                        rf.transforms.push(make_body_transform(sub(center, cam.eye), q, col, mat, *comp));
                        rf.draws.push(RetainedDraw {
                            mesh,
                            body_idx,
                            depth: cam.depth(center) as f32,
                            translucent: col.a() < 255,
                        });
                    }
                }
                Visual::GearMesh { body, comp, color, name, .. } => {
                    let Some(b) = usize::try_from(*body).ok().and_then(|i| snap.bodies.get(i)) else { continue };
                    let hl = highlight.contains(comp);
                    let q = [b[3], b[4], b[5], b[6]];
                    let x = [b[0], b[1], b[2]];
                    let app = if fixed.contains_key(comp) || hl { None } else { self.comp_appearances.get(comp) };
                    let mut col = if let Some(a) = app {
                        let alpha = ((a.opacity.clamp(0.05, 1.0) * 255.0).round() as u8).min(a.color[3].max(13));
                        Color32::from_rgba_unmultiplied(a.color[0], a.color[1], a.color[2], alpha)
                    } else {
                        fixed.get(comp).copied().unwrap_or(Color32::from_rgb(color[0], color[1], color[2]))
                    };
                    if hl {
                        col = BODY_HL_COL;
                    }
                    let mat = Some(app.map(|a| (a.metallic, a.roughness)).unwrap_or((0.65, 0.32)));

                    if cam.p(x).is_some() {
                        extra_anchors.push((*comp, x));
                    }
                    if self.show_names && !name.is_empty() && named.insert((*comp, name.as_str())) && cam.p(x).is_some()
                    {
                        extra_labels.push((x, name.clone(), tc));
                    }

                    if let Some(mesh) = self.retained.cache.get(sgen, idx).cloned() {
                        if !cam.visible(x, mesh.local_radius) {
                            continue;
                        }
                        let body_idx = rf.transforms.len() as u32;
                        rf.transforms.push(make_body_transform(sub(x, cam.eye), q, col, mat, *comp));
                        rf.draws.push(RetainedDraw {
                            mesh,
                            body_idx,
                            depth: cam.depth(x) as f32,
                            translucent: col.a() < 255,
                        });
                    }
                }
                Visual::Floor { height, .. } => {
                    if self.show_ground
                        && let Some(mesh) = self.retained.cache.get(sgen, idx).cloned()
                    {
                        let col = if dark { Color32::from_rgb(60, 64, 72) } else { Color32::from_rgb(190, 194, 200) };
                        let body_idx = rf.transforms.len() as u32;
                        rf.transforms.push(make_static_transform(
                            [-cam.eye[0], -cam.eye[1], *height - cam.eye[2]],
                            col,
                            u32::MAX,
                        ));
                        rf.draws.push(RetainedDraw {
                            mesh,
                            body_idx,
                            depth: cam.depth([0.0, 0.0, *height]) as f32,
                            translucent: false,
                        });
                    }
                }
                Visual::Terrain { comp, dynamic: None, x0, y0, .. } => {
                    if self.show_ground
                        && !dyn_terrain_comps.contains(comp)
                        && let Some(mesh) = self.retained.cache.get(sgen, idx).cloned()
                    {
                        let col = if dark { Color32::from_rgb(70, 76, 70) } else { Color32::from_rgb(178, 184, 172) };
                        let body_idx = rf.transforms.len() as u32;
                        rf.transforms.push(make_static_transform(
                            [*x0 - cam.eye[0], *y0 - cam.eye[1], -cam.eye[2]],
                            col,
                            *comp,
                        ));
                        rf.draws.push(RetainedDraw {
                            mesh,
                            body_idx,
                            depth: cam.depth([*x0, *y0, 0.0]) as f32,
                            translucent: false,
                        });
                    }
                }
                Visual::Terrain { comp, dynamic: Some(k), x0, y0, dx, nx, ny, base, .. } => {
                    if !self.show_ground || *nx < 2 || *ny < 2 || *dx <= 0.0 {
                        continue;
                    }
                    any_soil_terrain = true;
                    let tiles = snap.soil.get(*k).map(|v| v.as_slice()).unwrap_or(&[]);
                    let n = omp::run::TERRAIN_TILE;
                    let dx = *dx;
                    let base = *base;
                    let ts = dx * n as f64;
                    let (xe, ye) = (x0 + dx * (*nx as f64 - 1.0), y0 + dx * (*ny as f64 - 1.0));
                    let (ia, ib) = ((x0 / ts).floor() as i32, (xe / ts).ceil() as i32 - 1);
                    let (ja, jb) = ((y0 / ts).floor() as i32, (ye / ts).ceil() as i32 - 1);
                    let mut covered: HashSet<(i32, i32)> = HashSet::with_capacity(tiles.len());

                    for t in tiles {
                        if t.h.len() < (n + 1) * (n + 1) {
                            continue;
                        }
                        if t.i >= ia && t.i <= ib && t.j >= ja && t.j <= jb {
                            covered.insert((t.i, t.j));
                        }
                        let (ox, oy) = (t.i as f64 * ts, t.j as f64 * ts);
                        let (i_lo, i_hi) = soil_cell_span(ox, *x0, xe, dx, n);
                        let (j_lo, j_hi) = soil_cell_span(oy, *y0, ye, dx, n);
                        if i_lo >= i_hi || j_lo >= j_hi {
                            continue;
                        }
                        let Some(mesh) =
                            self.retained.cache.get_or_update_soil_tile(sgen, idx, t.i, t.j, &t.h, frame_stamp, || {
                                build_soil_tile_mesh(dx, base, n, i_lo, i_hi, j_lo, j_hi, t.h.as_slice())
                            })
                        else {
                            continue;
                        };
                        let tile_center =
                            [ox + 0.5 * (i_lo + i_hi) as f64 * dx, oy + 0.5 * (j_lo + j_hi) as f64 * dx, base];
                        if !cam.visible(tile_center, mesh.local_radius) {
                            continue;
                        }
                        let body_idx = rf.transforms.len() as u32;
                        rf.transforms.push(make_static_transform(
                            [ox - cam.eye[0], oy - cam.eye[1], base - cam.eye[2]],
                            Color32::WHITE,
                            *comp,
                        ));
                        rf.draws.push(RetainedDraw {
                            mesh,
                            body_idx,
                            depth: cam.depth(tile_center) as f32,
                            translucent: false,
                        });
                    }

                    // Fill any uncovered tiles (sparse terrain or pre-run preview) with coalesced flat sandy quads
                    let full_count = ((ib - ia + 1).max(0) as usize).saturating_mul((jb - ja + 1).max(0) as usize);
                    if covered.len() < full_count {
                        let flat_col = Color32::from_rgb(196, 172, 124);
                        for tj in ja..=jb {
                            let oy = tj as f64 * ts;
                            let (j_lo, j_hi) = soil_cell_span(oy, *y0, ye, dx, n);
                            if j_lo >= j_hi {
                                continue;
                            }
                            let (ya, yb) = (oy + j_lo as f64 * dx, oy + j_hi as f64 * dx);
                            let mut ti = ia;
                            while ti <= ib {
                                if covered.contains(&(ti, tj)) {
                                    ti += 1;
                                    continue;
                                }
                                let ox0 = ti as f64 * ts;
                                let (i_lo0, i_hi0) = soil_cell_span(ox0, *x0, xe, dx, n);
                                if i_lo0 >= i_hi0 {
                                    ti += 1;
                                    continue;
                                }
                                let xa = ox0 + i_lo0 as f64 * dx;
                                let mut xb = ox0 + i_hi0 as f64 * dx;
                                ti += 1;
                                while ti <= ib && !covered.contains(&(ti, tj)) {
                                    let ox = ti as f64 * ts;
                                    let (i_lo, i_hi) = soil_cell_span(ox, *x0, xe, dx, n);
                                    if i_lo >= i_hi {
                                        break;
                                    }
                                    xb = ox + i_hi as f64 * dx;
                                    ti += 1;
                                }
                                let a = [xa, ya, base];
                                let b = [xb, ya, base];
                                let c = [xb, yb, base];
                                let d = [xa, yb, base];
                                let up = [0.0, 0.0, 1.0];
                                for tri in [[a, b, c], [a, c, d]] {
                                    extra_tris.push(WorldTri {
                                        v: tri,
                                        n: [up; 3],
                                        col: [flat_col; 3],
                                        val: [f32::NAN; 3],
                                        mat: None,
                                        comp: *comp,
                                        shade: true,
                                        raw: false,
                                        blend: false,
                                        look: u32::MAX,
                                        tex: u32::MAX,
                                        no_shadow: false,
                                    });
                                }
                            }
                        }
                    }
                }
                Visual::Joint { .. } | Visual::Glyph { .. } | Visual::Marker { .. } => {
                    has_joint_glyph_marker = true;
                    dyn_visuals.push(v.clone());
                }
                _ => {
                    dyn_visuals.push(v.clone());
                }
            }
        }

        if any_soil_terrain {
            self.retained.cache.prune_soil_tiles(frame_stamp);
        }

        let full_bounds = self.bbox_opts_valid_fast(visuals, reference, o);
        let has_dyn_opts = !o.surfaces.is_empty()
            || !o.meshes.is_empty()
            || !o.lines3d.is_empty()
            || !o.polylines.is_empty()
            || !o.dots.is_empty()
            || !o.spheres.is_empty()
            || !o.sphere_batches.is_empty()
            || o.cad_preview.is_some()
            || o.mag_3d.is_some();

        let mut rs = if dyn_visuals.is_empty() && !has_dyn_opts {
            let mut rs = RenderScene::new(cam, true, self.cmap);
            append_ground_grid(&mut rs, full_bounds.unwrap_or(([-1.0; 3], [1.0; 3])), self.target, dark);
            rs
        } else {
            if has_joint_glyph_marker {
                dyn_visuals.extend(self.retained.body_size_stubs.iter().cloned());
            }
            self.extract_render_scene_with_bounds(cam, &dyn_visuals, snap, reference, o, dark, full_bounds)
        };

        rs.spheres.extend(extra_spheres);
        rs.tris.extend(extra_tris);
        if !extra_anchors.is_empty() {
            extra_anchors.extend(rs.anchors);
            rs.anchors = extra_anchors;
        }
        rs.labels.extend(extra_labels);

        (project(&rs, cam), rf, rs.legend)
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
    /// Whether the live ray-traced renderer (Enhanced / Path traced) will draw this frame.
    pub fn live_active(&self) -> bool {
        let err_active = self.live_err.is_some() && self.live.preset == self.live_prev;
        view3d_gpu::available() && self.live.preset != LivePreset::Raster && !err_active
    }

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
                converged: s.converged && !s.preparing,
                spp: if s.preparing { 0 } else { s.spp },
                max_spp,
            },
            _ => LiveExportState { live_active: true, converged: false, spp: 0, max_spp },
        }
    }

    fn frame_key(
        &mut self,
        visuals: &[Visual],
        snap: &Snapshot,
        reference: &Snapshot,
        o: &DrawOpts,
        rect: Rect,
        px: (usize, usize),
        dark: bool,
        gpu: bool,
        with_cam: bool,
    ) -> u64 {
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
        k.u64(
            self.show_names as u64
                | (self.show_ground as u64) << 1
                | (self.show_axes as u64) << 2
                | (dark as u64) << 3
                | (gpu as u64) << 4
                | (self.show_glyphs as u64) << 5
                | (self.ortho as u64) << 6,
        );
        k.str(self.effective_colormap().name());
        k.u64(theme::prefs().vp_backdrop as u64);
        k.u64(visuals.len() as u64);
        for v in visuals {
            k.visual(v, &mut self.surf_hashes);
        }
        if self.hidden_parts.is_empty() {
            k.u64(0);
        } else {
            let mut hkeys: Vec<&PartKey> = self.hidden_parts.iter().collect();
            hkeys.sort();
            k.u64(hkeys.len() as u64);
            for pk in hkeys {
                match pk {
                    PartKey::Named { comp, name } => {
                        k.u64(1);
                        k.u64(*comp as u64);
                        k.str(name);
                    }
                    PartKey::Link(c) => {
                        k.u64(2);
                        k.u64(*c as u64);
                    }
                    PartKey::Terrain(c) => {
                        k.u64(3);
                        k.u64(*c as u64);
                    }
                    PartKey::Floor => {
                        k.u64(4);
                    }
                }
            }
        }
        k.snapshot(snap, &mut self.soil_hashes);
        if std::ptr::eq(snap, reference) {
            k.u64(1);
        } else {
            k.u64(2);
            k.f64(reference.t);
            k.pod_sampled(&reference.bodies);
            k.pod_sampled(&reference.nodes);
            k.u64(reference.mp.len() as u64);
            for m in &reference.mp {
                k.pod_sampled(m);
            }
            k.u64(reference.particles.len() as u64);
            for p in &reference.particles {
                k.pod_sampled(p);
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
            let mut apps: Vec<(u32, &omp::materials::MaterialAppearance)> =
                self.comp_appearances.iter().map(|(&id, a)| (id, a)).collect();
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
            k.colors(c);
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
            k.colors(c);
            k.pod(n);
        }
        k.u64(o.liquids.len() as u64);
        for l in &o.liquids {
            k.u64(l.rev);
            k.u64(Arc::as_ptr(&l.verts) as usize as u64);
            k.u64(l.verts.len() as u64);
            k.u64(Arc::as_ptr(&l.tris) as usize as u64);
            k.u64(l.tris.len() as u64);
            k.u64(Arc::as_ptr(&l.normals) as usize as u64);
            k.u64(l.normals.len() as u64);
            k.u64(Arc::as_ptr(&l.foam) as usize as u64);
            k.u64(l.foam.len() as u64);
            k.u64(Arc::as_ptr(&l.field_colors) as usize as u64);
            k.u64(l.field_colors.len() as u64);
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
        k.u64(o.sphere_batches.len() as u64);
        for b in &o.sphere_batches {
            k.u64(Arc::as_ptr(b) as usize as u64);
            k.u64(b.len() as u64);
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
            k.u64(
                cad.pick_mode.map(|m| m as u64 + 1).unwrap_or(0)
                    | ((cad.show_edges as u64) << 8)
                    | ((cad.show_vertices as u64) << 9),
            );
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
            if let Some(ph) = o.mag_3d_phase
                && self.mag3d.animate_harmonic
            {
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
            k.u64(self.mag3d.iso_levels as u64);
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
        if !self.fitted {
            let fit_bounds = if !self.hidden_parts.is_empty() {
                let vis: Vec<Visual> = visuals.iter().filter(|v| !self.is_part_hidden(v)).cloned().collect();
                bbox_opts_valid(&vis, reference, o).or_else(|| bbox_opts_valid(visuals, reference, o))
            } else {
                bbox_opts_valid(visuals, reference, o)
            };
            if let Some((lo, hi)) = fit_bounds {
                self.fit_box(lo, hi);
                if let Some(c) = o.orbit_center {
                    self.target = c;
                }
            }
        }
        if let Some(c) = o.orbit_center
            && !self.user_panned
        {
            self.target = c;
        }
        if !self.gpu_failed && view3d_gpu::retained_supported() && !self.live_active() {
            self.sync_retained_scene(visuals);
        }
        let follow_bounds = if self.follow {
            let tracked = |v: &&Visual| {
                !self.is_part_hidden(v)
                    && matches!(v, Visual::Body { comp, .. } | Visual::GearMesh { comp, .. } | Visual::Mesh { comp, .. } | Visual::Particles { comp, .. } if Some(*comp) == self.track)
            };
            let track_single = self.track.is_some() && visuals.iter().any(|v| tracked(&v));
            let bounds = if track_single {
                omp::render::scene::bbox_iter_opt(visuals.iter().filter(tracked), snap)
            } else {
                self.bbox_primary_fast(visuals, snap).or_else(|| {
                    if !self.hidden_parts.is_empty() {
                        let vis: Vec<Visual> = visuals.iter().filter(|v| !self.is_part_hidden(v)).cloned().collect();
                        bbox_opts_valid(&vis, snap, o).or_else(|| self.bbox_opts_valid_fast(visuals, snap, o))
                    } else {
                        self.bbox_opts_valid_fast(visuals, snap, o)
                    }
                })
            };
            if let Some((lo, hi)) = bounds {
                if track_single {
                    self.follow_anchor = None;
                    self.target = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
                } else {
                    // Stabilize "follow whole model": use rotation-invariant per-body bounding
                    // spheres so spinning wheels/rotors never breathe horizontally, and only
                    // translate the camera target when both ends of the envelope move together
                    // (ignoring one-sided arm/link breathing). Apply a 5% vertical deadband for
                    // suspension/contact chatter, and lock target directly to the snapshot without
                    // wall-clock lag so discrete playback frames never drift backward then snap.
                    let stable = self.bbox_follow_stable(visuals, snap).unwrap_or((lo, hi));
                    let (slo, shi) = stable;
                    let skey = visuals_geom_key(visuals);
                    if let Some((_, ref_lo, ref_hi)) = self.follow_anchor.filter(|a| a.0 == skey) {
                        for k in 0..3 {
                            let ref_c = 0.5 * (ref_lo[k] + ref_hi[k]);
                            let ref_span = (ref_hi[k] - ref_lo[k]).abs();
                            let d_lo = slo[k] - ref_lo[k];
                            let d_hi = shi[k] - ref_hi[k];
                            let raw_shift = if d_lo > 0.0 && d_hi > 0.0 {
                                d_lo.min(d_hi)
                            } else if d_lo < 0.0 && d_hi < 0.0 {
                                d_lo.max(d_hi)
                            } else {
                                0.0
                            };
                            let eff_shift = if k == 2 {
                                let dead = 0.05 * ref_span.max(1e-3);
                                if raw_shift.abs() <= dead {
                                    0.0
                                } else {
                                    raw_shift - raw_shift.signum() * dead
                                }
                            } else {
                                raw_shift
                            };
                            self.target[k] = ref_c + eff_shift;
                        }
                    } else {
                        self.follow_anchor = Some((skey, slo, shi));
                        self.target = [0.5 * (slo[0] + shi[0]), 0.5 * (slo[1] + shi[1]), 0.5 * (slo[2] + shi[2])];
                    }
                }
            }
            bounds
        } else {
            self.follow_anchor = None;
            None
        };
        let mut ev = ViewEvents::default();
        let mut avail = ui.available_size();
        if ui.clip_rect().right().is_finite() {
            avail.x = avail.x.min((ui.clip_rect().right() - ui.cursor().min.x).max(100.0));
        }
        let avail = avail.max(Vec2::new(100.0, 100.0));
        let (resp, painter) = ui.allocate_painter(avail, Sense::click_and_drag());
        let rect = resp.rect;
        let dark = ui.visuals().dark_mode;
        robotics_viz::set_viewport_dark(dark);
        super::viewkit::paint_viewport_backdrop(&painter, rect, dark);
        let bg_top = theme::vp_bg(dark);
        let bg_bot = if theme::prefs().vp_backdrop == theme::VpBackdrop::Flat {
            bg_top
        } else {
            theme::vp_bg_bottom(dark)
        };

        let scene_bounds = self.bbox_opts_valid_fast(visuals, snap, o);
        let nav_bounds = follow_bounds.or(scene_bounds);
        let (min_dist, max_dist) = geom_nav::limits(scene_bounds.or(follow_bounds));
        let show_results_nav = !self.ext_nav && rect.width() > 260.0 && rect.height() > 180.0;
        let mut moved = false;
        if show_results_nav {
            let mut nav_st = std::mem::take(&mut self.nav);
            moved |= geom_nav::results_nav_begin(ui, self, &mut nav_st, rect);
            self.nav = nav_st;
        }
        let nav_claimed = show_results_nav && self.nav.claimed();

        let (shift, ctrl) = ui.input(|i| (i.modifiers.shift, i.modifiers.ctrl || i.modifiers.command));
        let primary_tool = o.paint_mode || o.box_select;
        // a brush or box tool owns the left button; the right button always pans
        let left_drag = !primary_tool && resp.dragged_by(egui::PointerButton::Primary);
        let mid_orbit = resp.dragged_by(egui::PointerButton::Middle) && !shift && !ctrl;
        let mid_pan = resp.dragged_by(egui::PointerButton::Middle) && shift;
        let mid_zoom = resp.dragged_by(egui::PointerButton::Middle) && ctrl;

        if !self.ext_nav && !nav_claimed && ((left_drag && !shift) || mid_orbit) {
            let d = resp.drag_delta();
            self.yaw -= d.x as f64 * 0.008;
            self.pitch = (self.pitch + d.y as f64 * 0.008).clamp(-1.55, 1.55);
            moved |= d != Vec2::ZERO;
        }
        let (r, u, f, mut eye) = self.basis();
        let pan = mid_pan || (left_drag && shift) || resp.dragged_by(egui::PointerButton::Secondary);
        if pan && !self.ext_nav && !nav_claimed {
            let d = resp.drag_delta();
            if d != Vec2::ZERO {
                let k = self.dist * 0.0015;
                self.target = add(self.target, add(scale(r, -d.x as f64 * k), scale(u, d.y as f64 * k)));
                self.user_panned = true;
                moved = true;
            }
        }
        if mid_zoom && !self.ext_nav && !nav_claimed {
            let d = resp.drag_delta();
            if d.y != 0.0 {
                self.dist = geom_nav::apply_zoom_factor(self.dist, (d.y as f64 * 0.01).exp(), min_dist, max_dist);
                moved = true;
            }
        }
        ev.hovered = resp.hovered() && !nav_claimed;
        if resp.hovered() && !self.ext_nav && !nav_claimed {
            let s = ui.input(|i| i.smooth_scroll_delta.y + (i.zoom_delta() - 1.0) * 200.0);
            if s != 0.0 {
                self.dist = geom_nav::apply_zoom_factor(self.dist, (-(s as f64) * 0.002).exp(), min_dist, max_dist);
                moved = true;
            }
        }
        let fit_asked = resp.double_clicked()
            || resp.double_clicked_by(egui::PointerButton::Middle)
            || (resp.hovered() && !self.ext_nav && geom_nav::fit_key(ui));
        if fit_asked && !self.ext_nav && !nav_claimed {
            if let Some((lo, hi)) = nav_bounds {
                self.fit_box(lo, hi);
            }
            if let Some(c) = o.orbit_center {
                self.target = c;
                self.user_panned = false;
            }
            moved = true;
        }
        if !self.ext_nav && (!self.dist.is_finite() || self.dist < min_dist) {
            self.dist = min_dist;
        }
        let now = ui.input(|i| i.time);
        if moved {
            self.last_motion = now;
        }
        let focal = if self.live_active()
            && (self.live.preset == omp::render::live::LivePreset::Pbr
                || self.live.color_mode == omp::render::pt::ColorMode::PhysicalSensor)
        {
            self.live.phys_cam.focal_px(rect.width()) as f64
        } else {
            rect.width().min(rect.height()) as f64 * 0.5 / (0.5f64 * 0.8).tan()
        };
        let (ortho_scale, ortho_inv_far) = if self.ortho {
            let (lo, hi) = self.bbox_opts_valid_fast(visuals, reference, o).unwrap_or(([-1.0; 3], [1.0; 3]));
            let rad = 0.5 * dot(sub(hi, lo), sub(hi, lo)).sqrt().max(1e-4);
            let eye_dist = self.dist.max(rad * 4.0 + rad.max(1e-3));
            eye = sub(self.target, scale(f, eye_dist));
            (focal / self.dist.max(1e-9), 0.5 / eye_dist)
        } else {
            (0.0, 0.0)
        };
        let cam =
            Cam { eye, r, u, f, focal, ortho: self.ortho, ortho_scale, ortho_inv_far, c: rect.center(), view: rect };
        let tc = if dark { Color32::WHITE } else { Color32::BLACK };
        let painter = painter.with_clip_rect(rect);

        // the live renderer (Enhanced / Path traced): its failure or the preset change decides which path draws
        if let Some(lv) = &self.live_view {
            let (st, err) = lv.status();
            if let Some(s) = st {
                if !s.preparing && s.spp > 0 && (s.tier == "T1" || s.tier == "T2") {
                    render_panel::confirm_traced_frame(&self.live);
                }
                self.live_status = Some(s);
            }
            if let Some(e) = err {
                eprintln!("3D view: live renderer failed, drawing with the raster: {e}");
                render_panel::clear_traced_confirmation();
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
        let interacting =
            !o.full_quality_export && (moved || resp.dragged() || o.animating || now - self.last_motion < 0.2);

        // resolution: full on the GPU; the software renderer caps the pixel count, lower while the
        // camera moves or an animation plays
        let ppp = ui.ctx().pixels_per_point();
        let use_gpu = !self.gpu_failed && view3d_gpu::available();
        let low_res = !o.full_quality_export && !use_gpu && !live_on && (o.animating || now - self.last_motion < 0.25);
        let budget = if low_res { 1.5e6 } else { 4.0e6 };
        let px_scale =
            if use_gpu { ppp } else { ppp.min((budget / (rect.width() * rect.height()).max(1.0)).sqrt()).max(0.5) };
        let (wpx, hpx) =
            ((rect.width() * px_scale).round().max(1.0) as usize, (rect.height() * px_scale).round().max(1.0) as usize);
        let scene_key = self.frame_key(visuals, snap, reference, o, rect, (wpx, hpx), dark, use_gpu, !live_on);
        let key = if live_on {
            scene_key.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ self.cam_key(rect, (wpx, hpx)) ^ 1
        } else {
            scene_key
        };
        if self.frame.as_ref().is_none_or(|fr| fr.key != key || fr.live != live_on) {
            if live_on {
                // world-space scene for the renderer (new revision when its inputs change; a moving camera keeps it), and the
                // overlay of egui projected through the current camera
                if self.live_scene.as_ref().is_none_or(|s| s.key != scene_key) {
                    let mut rs = self.extract_render_scene(&cam, visuals, snap, reference, o, dark);
                    rs.media = o.media.as_ref().map(|m| m.media.clone());
                    rs.base_dir = self.model_dir.clone();
                    self.live_rev += 1;
                    self.live_scene =
                        Some(LiveScene { key: scene_key, legend: rs.legend, scene: Arc::new(rs), rev: self.live_rev });
                }
                if let Some(ls) = &self.live_scene {
                    let (labels, anchors, overlay) = project_overlay(&ls.scene, &cam);
                    self.frame = Some(Frame {
                        key,
                        cam,
                        labels,
                        anchors,
                        legend: ls.legend,
                        overlay,
                        tex: egui::TextureId::default(),
                        on_gpu: false,
                        low_res: false,
                        live: true,
                    });
                }
            } else {
                let use_retained = use_gpu && view3d_gpu::retained_supported();
                let (mut sc, legend, shown) = if use_retained {
                    let (sc_ret, retained_frame, legend) =
                        self.build_gpu_scene_retained(&cam, visuals, snap, reference, o, dark);
                    let liquid_tris = project_liquids(&o.liquids, &cam);
                    let gv = self.gpu.get_or_insert_with(GpuView::default);
                    match gv.render(
                        &sc_ret,
                        Some(&retained_frame),
                        &liquid_tris,
                        rect.min,
                        wpx as u32,
                        hpx as u32,
                        px_scale,
                        bg_top,
                        bg_bot,
                    ) {
                        Ok(id) => (sc_ret, legend, Some((id, true))),
                        Err(e) => {
                            eprintln!("3D view: GPU rendering failed, switching to the software renderer: {e}");
                            self.gpu_failed = true;
                            self.gpu = None;
                            let (sc_cpu, leg_cpu) = self.build_scene(&cam, visuals, snap, reference, o, dark);
                            (sc_cpu, leg_cpu, None)
                        }
                    }
                } else {
                    let (sc_cpu, legend) = self.build_scene(&cam, visuals, snap, reference, o, dark);
                    let mut shown = None;
                    if use_gpu {
                        let liquid_tris = project_liquids(&o.liquids, &cam);
                        let gv = self.gpu.get_or_insert_with(GpuView::default);
                        match gv.render(&sc_cpu, None, &liquid_tris, rect.min, wpx as u32, hpx as u32, px_scale, bg_top, bg_bot) {
                            Ok(id) => shown = Some((id, true)),
                            Err(e) => {
                                eprintln!("3D view: GPU rendering failed, switching to the software renderer: {e}");
                                self.gpu_failed = true;
                                self.gpu = None;
                            }
                        }
                    }
                    (sc_cpu, legend, shown)
                };
                let (tex, on_gpu) = match shown {
                    Some(s) => s,
                    None => {
                        if !o.liquids.is_empty() {
                            append_liquid_cpu_tris(&mut sc, &o.liquids, &cam);
                        }
                        // z-buffered software rasterization, shown as a texture
                        let (img, pick) = zbuffer_image(&sc, rect.min, wpx, hpx, px_scale, bg_top, bg_bot, true);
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
                let overlay = sc.overlay.into_iter().map(|(pts, s)| (pts, Stroke::new(s.width, s.color))).collect();
                self.frame = Some(Frame {
                    key,
                    cam,
                    labels: sc.labels,
                    anchors,
                    legend,
                    overlay,
                    tex,
                    on_gpu,
                    low_res,
                    live: false,
                });
            }
        }
        let live_cam_key = if live_on { self.cam_key(rect, (wpx, hpx)) } else { 0 };
        let Some(fr) = self.frame.as_ref() else { return ev };
        if fr.low_res && !o.animating {
            // sharpen once the camera rests
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(260));
        }

        // picking: the component / sub-entity and depth of the pixel under the cursor
        if let Some(pp) = resp.hover_pos().filter(|_| !nav_claimed) {
            let mut live_hover_world: Option<[f64; 3]> = None;
            let hit = if fr.live {
                // Non-blocking cached CPU ray-pick over `live_scene` (never acquires renderer.read() or stalls GPU on hover).
                if let Some(ls) = &self.live_scene {
                    let pick_key = (ls.rev, live_cam_key, pp.x.round() as i32, pp.y.round() as i32);
                    let cached = if let Some((k, v)) = self.live_pick_cache
                        && (k == pick_key || interacting)
                    {
                        v
                    } else if interacting {
                        None
                    } else {
                        let v = ray_pick_live_scene_hit(&fr.cam, pp, &ls.scene);
                        self.live_pick_cache = Some((pick_key, v));
                        v
                    };
                    cached.map(|(id, z, pt)| {
                        live_hover_world = Some(pt);
                        (id, z)
                    })
                } else {
                    None
                }
            } else if fr.on_gpu {
                let (x, y) = (
                    ((pp.x - rect.min.x) * ppp).clamp(0.0, wpx as f32 - 1.0) as u32,
                    ((pp.y - rect.min.y) * ppp).clamp(0.0, hpx as f32 - 1.0) as u32,
                );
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
            // In CAD edge-picking mode, snap to the nearest visible edge segment within 8.5 px
            // so thin 1px solid edges are easy to pick and carry an exact on-edge 3D seed point.
            let mut edge_hit: Option<([f64; 3], u32, f32)> = None;
            if pt_hit.is_none()
                && let Some(cad) = o.cad_preview
                && cad.pick_mode == Some(PickEntityKind::Edge)
                && !cad.mesh.edge_segs.is_empty()
            {
                let max_z = surf_hit.map(|h| h.1 as f64 * 1.04).unwrap_or(f64::INFINITY);
                for (si, &[ia, ib]) in cad.mesh.edge_segs.iter().enumerate() {
                    let (Some(&pa), Some(&pb)) =
                        (cad.mesh.edge_pts.get(ia as usize), cad.mesh.edge_pts.get(ib as usize))
                    else {
                        continue;
                    };
                    let (Some((sa, za)), Some((sb, zb))) = (fr.cam.p(pa), fr.cam.p(pb)) else {
                        continue;
                    };
                    let ab = sb - sa;
                    let len2 = ab.length_sq();
                    let t = if len2 > 1e-6 { ((pp - sa).dot(ab) / len2).clamp(0.0, 1.0) } else { 0.0 };
                    let proj_pt = sa + ab * t;
                    let d = proj_pt.distance(pp);
                    if d > 8.5 {
                        continue;
                    }
                    // Perspective-correct interpolation factor along the 3D segment
                    let t_world = if !fr.cam.ortho && za > 1e-9 && zb > 1e-9 {
                        let inv_a = 1.0 / za;
                        let inv_b = 1.0 / zb;
                        let tf = t as f64;
                        let num = tf * inv_b;
                        let den = (1.0 - tf) * inv_a + num;
                        if den > 1e-12 { (num / den).clamp(0.0, 1.0) } else { tf }
                    } else {
                        t as f64
                    };
                    let z = za + (zb - za) * t_world;
                    if z > max_z {
                        continue;
                    }
                    if edge_hit.is_none_or(|(_, _, bd)| d < bd) {
                        let wp = [
                            pa[0] + (pb[0] - pa[0]) * t_world,
                            pa[1] + (pb[1] - pa[1]) * t_world,
                            pa[2] + (pb[2] - pa[2]) * t_world,
                        ];
                        let eid = cad.mesh.edge_ids.get(si).copied().unwrap_or(0);
                        edge_hit = Some((wp, PickSubId::new(PickEntityKind::Edge, eid).pack(), d));
                    }
                }
            }
            if let Some((wp, raw_id, _)) = pt_hit.or(edge_hit) {
                ev.hover_point = Some(wp);
                ev.hovered_sub = PickSubId::unpack(raw_id);
                if resp.clicked() {
                    ev.clicked_sub = ev.hovered_sub;
                    ev.clicked = Some(raw_id);
                }
            } else {
                match surf_hit {
                    Some((comp, z)) => {
                        if let Some(pt) = live_hover_world {
                            ev.hover_point = Some(pt);
                        } else if z.is_finite() {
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
                painter.add(lv.callback(
                    rect,
                    ls.scene.clone(),
                    ls.rev,
                    fr.cam,
                    wpx as u32,
                    hpx as u32,
                    settings,
                    interacting,
                ));
            }
            // accumulation goes on while the image is not converged; poll lightly while preparing off-thread
            if self.live_status.as_ref().is_some_and(|s| s.preparing) && !interacting {
                ui.ctx().request_repaint_after(std::time::Duration::from_millis(33));
            } else if interacting || self.live_status.as_ref().is_none_or(|s| !s.converged) {
                ui.ctx().request_repaint();
            }
        } else {
            painter.image(fr.tex, rect, Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)), Color32::WHITE);
        }
        if let Some(r) = active_box {
            painter.rect_filled(r, 0.0, theme::sel_box_fill_for(dark));
            painter.rect_stroke(r, 0.0, Stroke::new(1.5, theme::sel_box_stroke_for(dark)), egui::StrokeKind::Inside);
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
                painter.add(Shape::convex_polygon(
                    vec![tip, tip - u * h + n * h * 0.45, tip - u * h - n * h * 0.45],
                    *col,
                    Stroke::NONE,
                ));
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

        // Snapshot frame metadata we still need before mutably updating `self.label_cache` / `self.nav`
        let fr_key = fr.key;
        let fr_legend = fr.legend;
        let fr_anchors = fr.anchors.clone();
        let fr_labels = fr.labels.clone();

        draw_labels_cached(&painter, rect, fr_key, &fr_labels, dark, &mut self.label_cache);

        let scrim = theme::scrim_fill(dark);
        let scrim_stroke = Stroke::new(1.0, theme::popover_stroke(dark));

        // Built-in navigation overlay at the top-right (orientation gizmo + 2-row Fit/Reset & View/Persp bar below it)
        let mut results_gizmo_rect: Option<Rect> = None;
        let mut results_bar_rect: Option<Rect> = None;
        if show_results_nav {
            let mut nav_st = std::mem::take(&mut self.nav);
            let (_, gz_r, bar_r) = geom_nav::results_nav_finish(ui, self, &mut nav_st, rect, nav_bounds);
            self.nav = nav_st;
            results_gizmo_rect = Some(gz_r);
            results_bar_rect = Some(bar_r);
        }

        // Top-left bar: Render preset/settings controls (for CAD / external-nav views or when `live_ui` is on)
        let right_nav_bottom = results_bar_rect
            .map(|r| r.bottom())
            .or_else(|| results_gizmo_rect.map(|r| r.bottom()))
            .or_else(|| self.ext_nav.then(|| geom_nav::gizmo_overlay_rect(rect, None).bottom()));
        self.live_ui_rect = None;
        self.legend_rects.clear();
        let gizmo_rect =
            results_gizmo_rect.or_else(|| self.ext_nav.then(|| geom_nav::gizmo_overlay_rect(rect, None)));
        let show_follow_pill = gizmo_rect.is_some() && !visuals.is_empty() && rect.width() > 340.0;
        let show_render = self.live_ui && view3d_gpu::available() && rect.width() > 220.0;
        let show_vp_top = rect.width() > 220.0;
        if show_render || show_vp_top {
            let right_guard = gizmo_rect
                .map(|g| g.left() - if show_follow_pill { 176.0 } else { 8.0 })
                .unwrap_or(rect.right() - 8.0);
            let max_w = (right_guard - (rect.left() + 8.0)).max(150.0);
            let bar = Rect::from_min_max(
                Pos2::new(rect.left() + 8.0, rect.top() + 8.0),
                Pos2::new((rect.left() + 8.0 + max_w).min(rect.right() - 8.0), rect.top() + 48.0),
            );
            let salt = format!("v3d_live_{:p}", self as *const Self);
            let mut changed = false;
            let resp = ui.scope_builder(
                egui::UiBuilder::new().max_rect(bar).layout(egui::Layout::top_down(egui::Align::Min)),
                |ui| {
                    egui::Frame::NONE
                        .fill(scrim)
                        .stroke(scrim_stroke)
                        .corner_radius(theme::r_md())
                        .inner_margin(egui::Margin::symmetric(8, 4))
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.spacing_mut().item_spacing.x = 5.0;
                                if show_render {
                                    let info =
                                        PanelInfo { status: self.live_status.as_ref(), note: self.live_err.as_deref() };
                                    changed |= render_panel::overlay(ui, &mut self.live, info, &salt);
                                }
                                if show_render && show_vp_top {
                                    ui.separator();
                                }
                                if show_vp_top {
                                    changed |= geom_nav::draw_view_persp(ui, self);
                                }
                            });
                        });
                },
            );
            self.live_ui_rect = Some(resp.response.rect);
            if changed {
                ui.ctx().request_repaint();
            }
        }

        // Top-right camera tracking/following pill immediately to the left of the orbit compass
        if let Some(gz) = gizmo_rect
            && !visuals.is_empty()
            && rect.width() > 340.0
        {
            let pill_right = gz.left() - 8.0;
            let min_left = self.live_ui_rect.map_or(rect.left() + 8.0, |r| r.right() + 8.0);
            let avail_w = pill_right - min_left;
            if avail_w >= 88.0 {
                let area = Rect::from_min_max(
                    Pos2::new((pill_right - 196.0).max(min_left), gz.top() + 4.0),
                    Pos2::new(pill_right, gz.top() + 40.0),
                );
                let follow_salt = format!("v3d_follow_{:p}", self as *const Self);
                let prev_follow = (self.follow, self.track);
                let resp = ui.scope_builder(
                    egui::UiBuilder::new().max_rect(area).layout(egui::Layout::right_to_left(egui::Align::Min)),
                    |ui| {
                        egui::Frame::NONE
                            .fill(theme::panel_fill(dark).gamma_multiply(0.92))
                            .stroke(Stroke::new(1.0, theme::border_default(dark)))
                            .corner_radius(theme::r_md())
                            .inner_margin(egui::Margin::symmetric(6, 3))
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    self.follow_menu(ui, &follow_salt, visuals);
                                });
                            })
                    },
                );
                self.legend_rects.push(resp.inner.response.rect);
                if (self.follow, self.track) != prev_follow {
                    self.follow_anchor = None;
                    self.last_motion = now;
                    ui.ctx().request_repaint();
                }
            }
        }

        // Bottom-right rendering performance readout
        let mut perf_rect: Option<Rect> = None;
        if view3d_gpu::available() && rect.width() > 220.0 {
            let info_status = PanelInfo { status: self.live_status.as_ref(), note: self.live_err.as_deref() };
            if let Some((status_txt, status_col)) = render_panel::status_text(&self.live, info_status, dark) {
                let max_perf_w = (rect.width() - 24.0).max(120.0);
                let g = painter.layout(status_txt, FontId::monospace(theme::FONT_MIN), status_col, max_perf_w);
                let pad = Vec2::new(7.0, 3.0);
                let sz = g.size() + pad * 2.0;
                let bot_y = rect.bottom() - 10.0;
                let pill = Rect::from_min_size(Pos2::new(rect.right() - 10.0 - sz.x, bot_y - sz.y), sz);
                painter.rect_filled(pill, CornerRadius::same(theme::r_sm()), scrim);
                painter.rect_stroke(pill, CornerRadius::same(theme::r_sm()), scrim_stroke, StrokeKind::Inside);
                painter.galley(pill.min + pad, g, status_col);
                perf_rect = Some(pill);
            }
        }
        // PBR physical sensor exposure HUD badge (e.g. "f/8 | 1/250 s | ISO 100")
        if (self.live.color_mode == omp::render::pt::ColorMode::PhysicalSensor
            || self.live.preset == LivePreset::Pbr)
            && self.live.phys_cam.show_hud
            && rect.width() > 200.0
        {
            let hud_txt = self.live.phys_cam.hud_label();
            if !hud_txt.is_empty() {
                let g = painter.layout_no_wrap(hud_txt, FontId::monospace(theme::FONT_MIN), tc);
                let pad = Vec2::new(8.0, 3.0);
                let sz = g.size() + pad * 2.0;
                let bot_y = perf_rect.map_or(rect.bottom() - 10.0, |p| p.top() - 6.0);
                let hud_pill = Rect::from_min_size(Pos2::new(rect.right() - 10.0 - sz.x, bot_y - sz.y), sz);
                painter.rect_filled(hud_pill, CornerRadius::same(theme::r_sm()), scrim);
                painter.rect_stroke(hud_pill, CornerRadius::same(theme::r_sm()), scrim_stroke, StrokeKind::Inside);
                painter.galley(hud_pill.min + pad, g, tc);
                perf_rect = Some(match perf_rect {
                    Some(pr) => pr.union(hud_pill),
                    None => hud_pill,
                });
            }
        }
        self.perf_rect = perf_rect;

        // Top-left overlay readout (multi-line safe, plated with themed scrim, positioned below render controls if shown)
        let mut left_y = self.live_ui_rect.map_or(rect.top() + 8.0, |r| r.bottom() + 6.0);
        let mut left_right = self.live_ui_rect.map_or(rect.left() + 8.0, |r| r.right());
        if !o.overlay.is_empty() {
            let max_ov_w = (rect.width() * 0.56).max(160.0).min((rect.width() - 120.0).max(120.0));
            let ov_galley = painter.layout(o.overlay.clone(), FontId::monospace(12.0), tc, max_ov_w);
            let pad = Vec2::new(8.0, 5.0);
            let ov_rect = Rect::from_min_size(Pos2::new(rect.left() + 8.0, left_y), ov_galley.size() + pad * 2.0);
            painter.rect_filled(ov_rect, CornerRadius::same(theme::R_SM), scrim);
            painter.rect_stroke(ov_rect, CornerRadius::same(theme::R_SM), scrim_stroke, StrokeKind::Inside);
            painter.galley(ov_rect.min + pad, ov_galley, tc);
            left_y = ov_rect.bottom() + 6.0;
            left_right = left_right.max(ov_rect.right());
        }

        // Value tags: stacked boxes at component anchors (clamped inside rect), unanchored listed below `o.overlay`
        let mut stack: HashMap<u32, f32> = Default::default();
        let mut corner_y = left_y;
        let clamp_bounds = rect.shrink(4.0);
        for (c, t, col) in &o.tags {
            // the colors are picked for the dark viewport: darkened on the light one, as ink and as border
            let col = &if dark { *col } else { readable_on_light(*col, theme::vp_bg(false)) };
            let at = c.and_then(|c| fr_anchors.get(&c).copied().map(|p| (c, p)));
            let galley = painter.layout_no_wrap(t.clone(), FontId::monospace(12.0), *col);
            let pad = Vec2::new(4.0, 3.0);
            let box_sz = galley.size() + pad * 2.0;
            let (r, leader) = match at {
                Some((c, p)) => {
                    let k = stack.entry(c).or_insert(0.0);
                    let raw_tl = p + Vec2::new(14.0, -24.0 - *k);
                    *k += box_sz.y + 4.0;
                    let mut r = Rect::from_min_size(raw_tl, box_sz);
                    let dx = if r.right() > clamp_bounds.right() {
                        clamp_bounds.right() - r.right()
                    } else if r.left() < clamp_bounds.left() {
                        clamp_bounds.left() - r.left()
                    } else {
                        0.0
                    };
                    let dy = if r.bottom() > clamp_bounds.bottom() {
                        clamp_bounds.bottom() - r.bottom()
                    } else if r.top() < clamp_bounds.top() {
                        clamp_bounds.top() - r.top()
                    } else {
                        0.0
                    };
                    r = r.translate(Vec2::new(dx, dy));
                    (r, Some(p))
                }
                None => {
                    let r = Rect::from_min_size(Pos2::new(rect.left() + 8.0, corner_y), box_sz);
                    corner_y += box_sz.y + 4.0;
                    left_right = left_right.max(r.right());
                    (r, None)
                }
            };
            if let Some(p) = leader {
                let near = Pos2::new(p.x.clamp(r.left(), r.right()), p.y.clamp(r.top(), r.bottom()));
                painter.line_segment([p, near], Stroke::new(1.0, col.gamma_multiply(0.65)));
            }
            painter.rect_filled(r, CornerRadius::same(theme::R_SM), scrim);
            painter.rect_stroke(
                r,
                CornerRadius::same(theme::R_SM),
                Stroke::new(1.0, col.gamma_multiply(0.75)),
                StrokeKind::Inside,
            );
            painter.galley(r.min + pad, galley, *col);
        }

        // Colorbar legends: respect `theme::prefs().legend_pos` (Bottom horizontal centered bar vs Right vertical bar)
        // with interactive colormap & placement editing on click, never overlapping view tools or orientation gizmo.
        let eff_cmap = self.effective_colormap();
        let cm = move |t: f32| -> Color32 { Self::eval_colormap(eff_cmap, t) };
        let mut all_legends: Vec<(String, f32, f32)> = Vec::new();
        if let Some((lab, lo, hi)) = &o.legend {
            all_legends.push((lab.clone(), *lo, *hi));
        } else if let Some((lab, lo, hi)) = fr_legend {
            let lab = if lab == "\u{1}field" {
                if o.field_label.is_empty() { "field" } else { o.field_label.as_str() }
            } else {
                lab
            };
            all_legends.push((lab.to_string(), lo, hi));
        }
        for (lab, lo, hi) in &o.legends {
            all_legends.push((lab.clone(), *lo, *hi));
        }
        for (lab, lo, hi) in &mut all_legends {
            if let Some(&(clo, chi)) = self.legend_ranges.get(lab)
                && clo.is_finite()
                && chi.is_finite()
                && chi > clo
            {
                *lo = clo;
                *hi = chi;
            }
        }
        let mut bottom_legend_rect: Option<Rect> = None;
        if !all_legends.is_empty() {
            let view_salt = format!("v3d_leg_{:p}", self as *const Self);
            let bottom_right_top = perf_rect.map_or(rect.bottom() - 10.0, |p| p.top());
            let legend_pos = theme::prefs().legend_pos;

            let right_legends: Vec<(String, f32, f32)> = if legend_pos == theme::LegendPos::Bottom {
                let (lab, lo, hi) = all_legends[0].clone();
                let collapsed = self.legend_collapsed.get(&lab).copied().unwrap_or(false);
                let perf_left = perf_rect.map_or(rect.right() - 10.0, |p| p.left() - 10.0);
                let w = if collapsed {
                    156.0_f32.min((rect.width() - 24.0).max(96.0))
                } else {
                    276.0_f32.min((rect.width() - 24.0).max(160.0))
                };
                let h = if collapsed { 26.0 } else { 48.0 };
                let center_x = rect.center().x;
                let overlaps_perf = center_x + w * 0.5 > perf_left;
                let bot_y = if overlaps_perf { bottom_right_top - 8.0 } else { rect.bottom() - 10.0 };
                let leg_rect = Rect::from_center_size(Pos2::new(center_x, bot_y - h * 0.5), Vec2::new(w, h));
                let bg = theme::panel_fill(dark).gamma_multiply(0.92);
                let border = theme::border_default(dark);
                let ink = theme::ink_primary(dark);
                let muted = theme::ink_muted(dark);
                let leg_resp = ui
                    .interact(leg_rect, egui::Id::unique((&view_salt, "bot_leg")), Sense::click())
                    .on_hover_cursor(egui::CursorIcon::PointingHand)
                    .on_hover_text("Click to configure colormap and legend placement");
                let popup = egui::Popup::from_toggle_button_response(&leg_resp)
                    .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                    .align(egui::RectAlign::TOP);
                let pop_open = popup.is_open();
                let stroke = if leg_resp.hovered() || pop_open {
                    Stroke::new(1.5, theme::accent(dark))
                } else {
                    Stroke::new(1.0, border)
                };
                painter.rect(leg_rect, theme::r_md() as f32, bg, stroke, StrokeKind::Inside);

                if collapsed {
                    let sw = Rect::from_min_size(Pos2::new(leg_rect.left() + 8.0, leg_rect.center().y - 4.0), Vec2::new(28.0, 8.0));
                    for s in 0..12 {
                        let t0 = s as f32 / 12.0;
                        let t1 = (s + 1) as f32 / 12.0;
                        painter.rect_filled(
                            Rect::from_min_max(
                                Pos2::new(egui::lerp(sw.left()..=sw.right(), t0), sw.top()),
                                Pos2::new(egui::lerp(sw.left()..=sw.right(), t1) + 0.5, sw.bottom()),
                            ),
                            0.0,
                            cm((t0 + t1) * 0.5),
                        );
                    }
                    painter.rect_stroke(sw, 1.0, Stroke::new(1.0, border), StrokeKind::Inside);
                    let g_hdr = painter.layout_no_wrap(lab.clone(), theme::font_medium(11.0), ink);
                    let clip = Rect::from_min_max(Pos2::new(sw.right() + 6.0, leg_rect.top()), Pos2::new(leg_rect.right() - 8.0, leg_rect.bottom()));
                    painter.with_clip_rect(clip).galley(Pos2::new(clip.left(), leg_rect.center().y - g_hdr.size().y * 0.5), g_hdr, ink);
                } else {
                    let g_hdr = painter.layout_no_wrap(lab.clone(), theme::font_medium(11.0), ink);
                    let hdr_clip = Rect::from_min_max(
                        Pos2::new(leg_rect.left() + 8.0, leg_rect.top()),
                        Pos2::new(leg_rect.right() - 22.0, leg_rect.top() + 20.0),
                    );
                    painter.with_clip_rect(hdr_clip).galley(Pos2::new(hdr_clip.left(), leg_rect.top() + 4.0), g_hdr, ink);
                    painter.text(
                        Pos2::new(leg_rect.right() - 12.0, leg_rect.top() + 10.0),
                        Align2::CENTER_CENTER,
                        "▾",
                        FontId::proportional(theme::FONT_MIN),
                        muted,
                    );
                    let bar = Rect::from_min_max(
                        Pos2::new(leg_rect.left() + 8.0, leg_rect.top() + 21.0),
                        Pos2::new(leg_rect.right() - 8.0, leg_rect.top() + 30.0),
                    );
                    let steps = 32usize;
                    for s in 0..steps {
                        let t0 = s as f32 / steps as f32;
                        let t1 = (s + 1) as f32 / steps as f32;
                        painter.rect_filled(
                            Rect::from_min_max(
                                Pos2::new(egui::lerp(bar.left()..=bar.right(), t0), bar.top()),
                                Pos2::new(egui::lerp(bar.left()..=bar.right(), t1) + 0.5, bar.bottom()),
                            ),
                            0.0,
                            cm((t0 + t1) * 0.5),
                        );
                    }
                    painter.rect_stroke(bar, 1.5, Stroke::new(1.0, border), StrokeKind::Inside);
                    let g_lo = painter.layout_no_wrap(super::viewkit::fmt2(lo as f64), FontId::monospace(theme::FONT_MIN), muted);
                    let g_mid = painter.layout_no_wrap(
                        super::viewkit::fmt2(0.5 * (lo as f64 + hi as f64)),
                        FontId::monospace(theme::FONT_MIN),
                        muted,
                    );
                    let g_hi = painter.layout_no_wrap(super::viewkit::fmt2(hi as f64), FontId::monospace(theme::FONT_MIN), muted);
                    painter.galley(Pos2::new(bar.left(), bar.bottom() + 2.0), g_lo, muted);
                    if bar.width() > 140.0 {
                        painter.galley(Pos2::new(bar.center().x - g_mid.size().x * 0.5, bar.bottom() + 2.0), g_mid, muted);
                    }
                    painter.galley(Pos2::new(bar.right() - g_hi.size().x, bar.bottom() + 2.0), g_hi, muted);
                }
                let mut edit = LegendEdit::default();
                let mut toggle_collapse = false;
                let cur_custom = self.legend_ranges.get(&lab).copied();
                let unit_str = lab
                    .rsplit_once('[')
                    .and_then(|(_, r)| r.split_once(']').map(|(u, _)| u.trim()))
                    .unwrap_or("");
                let u_sel = super::viewkit::UnitSel::get(ui.ctx(), unit_str);
                popup.show(|ui| {
                    edit = legend_config_ui(ui, (&view_salt, "bot_cm"), eff_cmap, legend_pos, cur_custom, (lo, hi), &u_sel);
                    ui.separator();
                    let col_lbl = if collapsed { "Expand legend" } else { "Minimize legend" };
                    if ui.button(col_lbl).clicked() {
                        toggle_collapse = true;
                        ui.close();
                    }
                });
                self.apply_legend_edit(ui.ctx(), &lab, edit);
                if toggle_collapse {
                    self.legend_collapsed.insert(lab, !collapsed);
                    ui.ctx().request_repaint();
                }
                self.legend_rects.push(leg_rect);
                bottom_legend_rect = Some(leg_rect);
                all_legends.into_iter().skip(1).collect()
            } else {
                all_legends
            };

            if !right_legends.is_empty() {
                let top_guard = right_nav_bottom.map_or(rect.top() + 8.0, |b| b + 8.0);
                let bottom_guard = bottom_right_top - 8.0;
                let avail_h = (bottom_guard - top_guard).max(0.0);

                let card_w = 112.0_f32.min((rect.right() - (left_right + 14.0)).max(84.0));
                let tab_h = 24.0_f32;
                let gap = 6.0_f32;
                let title_px = 6.0_f32;
                let title_py = 3.0_f32;
                let bar_pad = 3.0_f32;
                let gap_x = 5.0_f32;
                let gap_y = 4.0_f32;
                let btn_h = 18.0_f32;
                let bar_h = if right_legends.len() > 1 { 112.0_f32 } else { 136.0_f32 };

                let galleys: Vec<Arc<egui::Galley>> = right_legends
                    .iter()
                    .map(|(lab, _, _)| {
                        painter.layout(
                            lab.clone(),
                            FontId::proportional(theme::FONT_MIN),
                            tc,
                            (card_w - 2.0 * title_px).max(52.0),
                        )
                    })
                    .collect();
                let exp_heights: Vec<f32> = galleys
                    .iter()
                    .map(|g| (g.size().y.max(13.0) + 2.0 * title_py) + gap_y + (bar_h + 2.0 * bar_pad) + gap_y + btn_h)
                    .collect();

                let n = right_legends.len();
                let mut expanded = vec![false; n];
                let mut used_h = (n as f32) * tab_h + (n.saturating_sub(1) as f32) * gap;
                for i in 0..n {
                    if self.legend_collapsed.get(&right_legends[i].0) == Some(&false) {
                        let extra = (exp_heights[i] - tab_h).max(0.0);
                        if used_h + extra <= avail_h + 1.0 {
                            expanded[i] = true;
                            used_h += extra;
                        }
                    }
                }
                for i in 0..n {
                    if !expanded[i] && self.legend_collapsed.get(&right_legends[i].0) != Some(&true) {
                        let extra = (exp_heights[i] - tab_h).max(0.0);
                        if used_h + extra <= avail_h + 1.0 {
                            expanded[i] = true;
                            used_h += extra;
                        }
                    }
                }

                let right_x = rect.right() - 10.0;
                let mut cur_y = top_guard;
                for (i, ((lab, lo, hi), g)) in right_legends.into_iter().zip(galleys).enumerate() {
                    if cur_y + tab_h > bottom_guard + 2.0 {
                        break;
                    }
                    if expanded[i] {
                        let h_card = exp_heights[i].min((bottom_guard - cur_y).max(tab_h));
                        let title_box_h = g.size().y.max(13.0) + 2.0 * title_py;
                        let actual_bar_h = (h_card - title_box_h - gap_y - 2.0 * bar_pad - gap_y - btn_h).max(36.0);
                        let (title_box, bar_box) = draw_legend(
                            &painter,
                            rect,
                            right_x,
                            cur_y,
                            actual_bar_h,
                            g,
                            lo,
                            hi,
                            tc,
                            dark,
                            &cm,
                            &mut self.legend_rects,
                        );
                        let cfg_resp = ui
                            .interact(title_box.union(bar_box), egui::Id::unique((&view_salt, "rcfg", i)), Sense::click())
                            .on_hover_cursor(egui::CursorIcon::PointingHand)
                            .on_hover_text("Click to configure colormap and legend placement");
                        let rpop = egui::Popup::from_toggle_button_response(&cfg_resp)
                            .close_behavior(egui::PopupCloseBehavior::CloseOnClickOutside)
                            .align(egui::RectAlign::LEFT_START);
                        if cfg_resp.hovered() || rpop.is_open() {
                            painter.rect_stroke(
                                title_box,
                                CornerRadius::same(theme::r_sm()),
                                Stroke::new(1.5, theme::accent(dark)),
                                StrokeKind::Inside,
                            );
                        }
                        let mut edit = LegendEdit::default();
                        let cur_custom = self.legend_ranges.get(&lab).copied();
                        let unit_str = lab
                            .rsplit_once('[')
                            .and_then(|(_, r)| r.split_once(']').map(|(u, _)| u.trim()))
                            .unwrap_or("");
                        let u_sel = super::viewkit::UnitSel::get(ui.ctx(), unit_str);
                        rpop.show(|ui| {
                            let salt = (&view_salt, "rcm", i);
                            edit = legend_config_ui(ui, salt, eff_cmap, legend_pos, cur_custom, (lo, hi), &u_sel);
                        });
                        self.apply_legend_edit(ui.ctx(), &lab, edit);

                        // Collapse button placed cleanly below the tick text
                        let btn_font = FontId::proportional(theme::FONT_MIN);
                        let btn_col_base = ui.visuals().weak_text_color();
                        let g_btn_measure = painter.layout_no_wrap("▸ Hide".to_string(), btn_font.clone(), tc);
                        let btn_w = g_btn_measure.size().x + 10.0;
                        let btn_right = (bar_box.left() - gap_x).max(rect.left() + 4.0 + btn_w).min(right_x);
                        let btn_rect = Rect::from_min_size(
                            Pos2::new((btn_right - btn_w).max(rect.left() + 4.0), bar_box.bottom() + gap_y),
                            Vec2::new(btn_w, btn_h),
                        );
                        let btn_resp = ui.interact(btn_rect, egui::Id::unique((&view_salt, "min", i)), Sense::click());
                        let btn_fill =
                            if btn_resp.hovered() { theme::scrim_fill(dark).gamma_multiply(1.15) } else { scrim };
                        let btn_stroke =
                            if btn_resp.hovered() { Stroke::new(1.0, theme::accent(dark)) } else { scrim_stroke };
                        painter.rect_filled(btn_rect, CornerRadius::same(theme::r_sm()), btn_fill);
                        painter.rect_stroke(btn_rect, CornerRadius::same(theme::r_sm()), btn_stroke, StrokeKind::Inside);
                        let btn_col = if btn_resp.hovered() { tc } else { btn_col_base };
                        painter.text(btn_rect.center(), Align2::CENTER_CENTER, "▸ Hide", btn_font, btn_col);
                        if btn_resp.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                        }
                        if btn_resp.on_hover_text(format!("Collapse '{lab}' legend")).clicked() {
                            self.legend_collapsed.insert(lab, true);
                            ui.ctx().request_repaint();
                        }
                        self.legend_rects.push(btn_rect);
                        cur_y = btn_rect.bottom() + gap;
                    } else {
                        let max_lbl_w = (rect.right() - (left_right + 48.0)).clamp(56.0, 168.0);
                        let tg = painter.layout_no_wrap(lab.clone(), FontId::proportional(theme::FONT_MIN), tc);
                        let lbl_w = tg.size().x.min(max_lbl_w);
                        let tab_w = (lbl_w + 34.0).min(rect.width() - 16.0);
                        let tab = Rect::from_min_max(
                            Pos2::new((right_x - tab_w).max(rect.left() + 4.0), cur_y),
                            Pos2::new(right_x, cur_y + tab_h),
                        );
                        let tab_resp = ui.interact(tab, egui::Id::unique((&view_salt, "tab", i)), Sense::click());
                        let fill = if tab_resp.hovered() { theme::scrim_fill(dark).gamma_multiply(1.15) } else { scrim };
                        painter.rect_filled(tab, CornerRadius::same(theme::r_sm()), fill);
                        painter.rect_stroke(tab, CornerRadius::same(theme::r_sm()), scrim_stroke, StrokeKind::Inside);

                        painter.text(
                            Pos2::new(tab.left() + 8.0, tab.center().y),
                            Align2::CENTER_CENTER,
                            "◂",
                            FontId::proportional(11.0),
                            tc,
                        );
                        let sw = Rect::from_center_size(Pos2::new(tab.left() + 19.0, tab.center().y), Vec2::new(6.0, 14.0));
                        for s in 0..7 {
                            let t0 = s as f32 / 7.0;
                            let y1 = sw.bottom() - t0 * sw.height();
                            let y0 = sw.bottom() - (s + 1) as f32 / 7.0 * sw.height();
                            painter.rect_filled(
                                Rect::from_min_max(Pos2::new(sw.left(), y0), Pos2::new(sw.right(), y1)),
                                0.0,
                                cm(t0 + 0.5 / 7.0),
                            );
                        }
                        painter.rect_stroke(sw, 0.0, Stroke::new(1.0, theme::border_strong(dark)), StrokeKind::Outside);
                        let clip_lbl = Rect::from_min_max(
                            Pos2::new(sw.right() + 5.0, tab.top()),
                            Pos2::new(tab.right() - 6.0, tab.bottom()),
                        );
                        painter.with_clip_rect(clip_lbl).galley(
                            Pos2::new(clip_lbl.left(), tab.center().y - tg.size().y * 0.5),
                            tg,
                            tc,
                        );

                        if tab_resp.hovered() {
                            ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                        }
                        if tab_resp.on_hover_text(format!("Expand '{lab}' legend")).clicked() {
                            self.legend_collapsed.insert(lab, false);
                            ui.ctx().request_repaint();
                        }
                        self.legend_rects.push(tab);
                        cur_y = tab.bottom() + gap;
                    }
                }
            }
        }

        // Bottom-left shortcut hint pill (clamped so it never overlaps the bottom legend or performance pill)
        let hint = o.hint.clone().unwrap_or_else(|| super::viewkit::nav_hint(super::viewkit::NavMode::Results).into());
        let mut hint_max_right = rect.right() - 10.0;
        if let Some(p) = perf_rect {
            hint_max_right = hint_max_right.min(p.left() - 10.0);
        }
        if let Some(bl) = bottom_legend_rect
            && bl.bottom() > rect.bottom() - 62.0
        {
            hint_max_right = hint_max_right.min(bl.left() - 10.0);
        }
        let hint_left = ui
            .ctx()
            .data(|m| m.get_temp::<egui::Rect>(egui::Id::unique("omp_free_canvas_rect")))
            .map(|fr| fr.left().max(rect.left() + 10.0))
            .unwrap_or(rect.left() + 10.0);
        let hint_avail_w = hint_max_right - hint_left;
        if !hint.is_empty() && hint_avail_w > 130.0 {
            let hint_col = theme::ink_muted(dark);
            let g =
                painter.layout(hint, FontId::proportional(theme::FONT_MIN), hint_col, (hint_avail_w - 14.0).max(80.0));
            let pad = Vec2::new(7.0, 3.0);
            let sz = g.size() + pad * 2.0;
            let pill = Rect::from_min_size(Pos2::new(hint_left, rect.bottom() - 10.0 - sz.y), sz);
            painter.rect_filled(pill, CornerRadius::same(theme::r_sm()), scrim);
            painter.rect_stroke(pill, CornerRadius::same(theme::r_sm()), scrim_stroke, StrokeKind::Inside);
            painter.galley(pill.min + pad, g, hint_col);
        }
        ev
    }

    fn basis(&self) -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
        Cam::basis(self.yaw, self.pitch, self.dist, self.target)
    }
}

/// The part of `project` that egui draws (labels, value-tag anchors, joint markers) of a world-space scene, without its triangles.
fn project_overlay(
    rs: &RenderScene,
    cam: &Cam,
) -> (Vec<(Pos2, String, Color32)>, HashMap<u32, Pos2>, Vec<(Vec<Pos2>, Stroke)>) {
    let mut anchors: HashMap<u32, Pos2> = HashMap::new();
    for (c, p) in &rs.anchors {
        if let Some(s) = cam.p(*p) {
            anchors.entry(*c).or_insert(s.0);
        }
    }
    let overlay = rs
        .overlay
        .iter()
        .filter_map(|d| cam.p(d.p).map(|s| (vec![s.0, s.0 + Vec2::new(0.1, 0.0)], Stroke::new(d.size, d.color))))
        .collect();
    let labels = rs.labels.iter().filter_map(|(p, t, c)| cam.p(*p).map(|s| (s.0, t.clone(), *c))).collect();
    (labels, anchors, overlay)
}

/// Non-blocking CPU ray-triangle / ray-sphere / screen-space segment pick for live modes
/// (`Enhanced` / `Path traced`), returning `(comp_id, camera_depth, world_point)` without stalling the GPU.
fn ray_pick_live_scene_hit(cam: &Cam, pp: Pos2, scene: &RenderScene) -> Option<(u32, f32, [f64; 3])> {
    let dx = (pp.x - cam.c.x) as f64;
    let dy = (cam.c.y - pp.y) as f64;
    let (orig, dir) = if cam.ortho {
        let inv = 1.0 / cam.ortho_scale.max(1e-12);
        (add(cam.eye, add(scale(cam.r, dx * inv), scale(cam.u, dy * inv))), cam.f)
    } else {
        let inv_f = 1.0 / cam.focal.max(1e-12);
        let d = add(cam.f, add(scale(cam.r, dx * inv_f), scale(cam.u, dy * inv_f)));
        (cam.eye, norm(d))
    };

    let mut best_z = f64::INFINITY;
    let mut best: Option<(u32, f32, [f64; 3])> = None;

    // Möller–Trumbore ray-triangle intersection (double-sided, opaque surfaces matching the GPU ID pass)
    for t in &scene.tris {
        if t.blend || t.comp == BG_ID {
            continue;
        }
        let e1 = sub(t.v[1], t.v[0]);
        let e2 = sub(t.v[2], t.v[0]);
        let pvec = cross(dir, e2);
        let det = dot(e1, pvec);
        if det.abs() < 1e-12 {
            continue;
        }
        let inv_det = 1.0 / det;
        let tvec = sub(orig, t.v[0]);
        let u = dot(tvec, pvec) * inv_det;
        if !(0.0..=1.0).contains(&u) {
            continue;
        }
        let qvec = cross(tvec, e1);
        let v = dot(dir, qvec) * inv_det;
        if v < 0.0 || u + v > 1.0 {
            continue;
        }
        let dist = dot(e2, qvec) * inv_det;
        if dist > 1e-6 {
            let pt = add(orig, scale(dir, dist));
            let z = dot(sub(pt, cam.eye), cam.f);
            if z > 1e-6 && z < best_z {
                best_z = z;
                best = Some((t.comp, z as f32, pt));
            }
        }
    }

    // Ray-sphere intersection
    for s in &scene.spheres {
        if s.comp == BG_ID {
            continue;
        }
        let oc = sub(orig, s.center);
        let b = dot(oc, dir);
        let c = dot(oc, oc) - s.radius * s.radius;
        let disc = b * b - c;
        if disc >= 0.0 {
            let sq = disc.sqrt();
            let dist = if -b - sq > 1e-6 { -b - sq } else { -b + sq };
            if dist > 1e-6 {
                let pt = add(orig, scale(dir, dist));
                let z = dot(sub(pt, cam.eye), cam.f);
                if z > 1e-6 && z < best_z {
                    best_z = z;
                    best = Some((s.comp, z as f32, pt));
                }
            }
        }
    }

    // Pickable line segments (screen-space capsule distance, biased slightly closer like GPU `seg_id`)
    for seg in &scene.segs {
        if seg.id == BG_ID || seg.id == u32::MAX {
            continue;
        }
        let (Some((pa, za)), Some((pb, zb))) = (cam.p(seg.a), cam.p(seg.b)) else { continue };
        let ab = pb - pa;
        let l2 = ab.x * ab.x + ab.y * ab.y;
        let d = pp - pa;
        let t = if l2 > 1e-6 { ((d.x * ab.x + d.y * ab.y) / l2).clamp(0.0, 1.0) } else { 0.0 };
        let closest = pa + ab * t;
        let tol = seg.half + 3.5;
        let dd = pp - closest;
        if dd.x * dd.x + dd.y * dd.y <= tol * tol {
            let z = za + (zb - za) * t as f64;
            if z > 1e-6 && z * 0.995 < best_z {
                best_z = z * 0.995;
                let pt = add(seg.a, scale(sub(seg.b, seg.a), t as f64));
                best = Some((seg.id, z as f32, pt));
            }
        }
    }

    best
}

fn draw_legend(
    painter: &egui::Painter,
    rect: Rect,
    right_x: f32,
    top_y: f32,
    h: f32,
    g: Arc<egui::Galley>,
    lo: f32,
    hi: f32,
    tc: Color32,
    dark: bool,
    cm: &dyn Fn(f32) -> Color32,
    legend_rects: &mut Vec<Rect>,
) -> (Rect, Rect) {
    let title_px = 6.0;
    let title_py = 3.0;
    let bar_w = 14.0;
    let bar_pad = 3.0;
    let bar_box_w = bar_w + 2.0 * bar_pad;
    let tick_px = 4.0;
    let tick_py = 1.5;
    let gap_x = 5.0;
    let gap_y = 4.0;

    // Separate compact background box for the title text
    let title_w = (g.size().x + 2.0 * title_px).min((rect.width() - 12.0).max(40.0));
    let title_h = g.size().y.max(13.0) + 2.0 * title_py;
    let title_left = (right_x - title_w).max(rect.left() + 4.0);
    let title_box = Rect::from_min_size(Pos2::new(title_left, top_y), Vec2::new(title_w, title_h));
    super::viewkit::paint_colorbar_pill(painter, title_box, dark);
    let title_clip = Rect::from_min_max(
        Pos2::new(title_box.left() + title_px, title_box.top()),
        Pos2::new((title_box.right() - title_px).max(title_box.left() + title_px), title_box.bottom()),
    );
    painter.with_clip_rect(title_clip).galley(
        Pos2::new(title_clip.left(), title_box.center().y - 0.5 * g.size().y),
        g,
        tc,
    );
    legend_rects.push(title_box);

    // Tight background box ONLY around the gradient bar strip
    let bar_box_h = h + 2.0 * bar_pad;
    let bar_box_left = (right_x - bar_box_w).max(rect.left() + 4.0);
    let bar_box =
        Rect::from_min_size(Pos2::new(bar_box_left, title_box.bottom() + gap_y), Vec2::new(bar_box_w, bar_box_h));
    super::viewkit::paint_colorbar_pill(painter, bar_box, dark);
    let bar = bar_box.shrink(bar_pad);
    let n = 32;
    for i in 0..n {
        let t0 = i as f32 / n as f32;
        let y1 = bar.bottom() - t0 * h;
        let y0 = bar.bottom() - (i + 1) as f32 / n as f32 * h;
        painter.rect_filled(
            Rect::from_min_max(Pos2::new(bar.left(), y0), Pos2::new(bar.right(), y1)),
            0.0,
            cm(t0 + 0.5 / n as f32),
        );
    }
    painter.rect_stroke(bar, 0.0, Stroke::new(1.0, theme::border_strong(dark)), StrokeKind::Outside);
    legend_rects.push(bar_box);

    // Separate compact background pills for the min/mid/max tick labels to the left of the bar box
    let font = FontId::proportional(theme::FONT_MIN);
    let g_hi = painter.layout_no_wrap(super::viewkit::fmt2(hi as f64), font.clone(), tc);
    let g_mid = painter.layout_no_wrap(super::viewkit::fmt2(0.5 * (lo as f64 + hi as f64)), font.clone(), tc);
    let g_lo = painter.layout_no_wrap(super::viewkit::fmt2(lo as f64), font, tc);
    let tick_right = bar_box.left() - gap_x;
    let mut draw_tick = |pill_top: f32, gt: Arc<egui::Galley>| {
        let pw = gt.size().x + 2.0 * tick_px;
        let ph = gt.size().y + 2.0 * tick_py;
        let left = (tick_right - pw).max(rect.left() + 4.0);
        if left + pw > bar_box.left() - 1.0 {
            return;
        }
        let pill = Rect::from_min_size(Pos2::new(left, pill_top), Vec2::new(pw, ph));
        super::viewkit::paint_colorbar_pill(painter, pill, dark);
        painter.galley(Pos2::new(pill.left() + tick_px, pill.center().y - 0.5 * gt.size().y), gt, tc);
        legend_rects.push(pill);
    };
    let hi_h = g_hi.size().y + 2.0 * tick_py;
    let mid_h = g_mid.size().y + 2.0 * tick_py;
    let lo_h = g_lo.size().y + 2.0 * tick_py;
    draw_tick(bar.top(), g_hi);
    if h >= hi_h + mid_h + lo_h + 6.0 {
        draw_tick(bar.center().y - 0.5 * mid_h, g_mid);
    }
    draw_tick(bar.bottom() - lo_h, g_lo);

    (title_box, bar_box)
}

/// Renders `visuals` at `snap` into an image (software rasterizer; used for thumbnails).
pub fn render_image(visuals: &[Visual], snap: &Snapshot, w: usize, h: usize, dark: bool) -> egui::ColorImage {
    let mut v = View3D { field: Field::None, ..Default::default() };
    v.fit(visuals, snap);
    v.dist *= 0.62;
    let (r, u, f, eye) = v.basis();
    let rect = Rect::from_min_size(Pos2::ZERO, Vec2::new(w as f32, h as f32));
    let cam = Cam {
        eye,
        r,
        u,
        f,
        focal: rect.width().min(rect.height()) as f64 * 0.5 / (0.5f64 * 0.8).tan(),
        ortho: false,
        ortho_scale: 0.0,
        ortho_inv_far: 0.0,
        c: rect.center(),
        view: rect,
    };
    let o = DrawOpts::default();
    let (sc, _) = v.build_scene(&cam, visuals, snap, snap, &o, dark);
    let bg = theme::vp_bg(dark);
    zbuffer_image(&sc, Pos2::ZERO, w, h, 1.0, bg, bg, false).0
}

/// Software z-buffer rendering of a projected scene as an egui image (see [`cpu_raster::rasterize`]).
fn zbuffer_image(
    sc: &Scene,
    origin: Pos2,
    w: usize,
    h: usize,
    scale: f32,
    bg_top: Color32,
    bg_bot: Color32,
    pick: bool,
) -> (egui::ColorImage, Option<CpuPick>) {
    let mut r = cpu_raster::rasterize(sc, origin, w, h, scale, bg_top, pick);
    if bg_top != bg_bot && h > 1 && w > 0 {
        let inv_h = 1.0 / (h - 1) as f32;
        for y in 0..h {
            let t = y as f32 * inv_h;
            let row_bg = super::viewkit::mix(bg_top, bg_bot, t);
            let row = &mut r.pixels[y * w..(y + 1) * w];
            for px in row.iter_mut() {
                if *px == bg_top {
                    *px = row_bg;
                }
            }
        }
    }
    (egui::ColorImage { size: [w, h], pixels: r.pixels, source_size: Vec2::new(w as f32, h as f32) }, r.pick)
}

/// Draws part labels without overlap, caching the ring-search placement across frames when
/// `(frame_key, dark, view)` are unchanged.
/// What the user changed in a legend's popover.
#[derive(Default)]
struct LegendEdit {
    cmap: Option<omp::colormap::Colormap>,
    pos: Option<theme::LegendPos>,
    /// `Some(None)` returns to the automatic range.
    range: Option<Option<(f32, f32)>>,
}

/// Body of the popover of a field legend: color map, placement and range.
fn legend_config_ui(
    ui: &mut egui::Ui,
    salt: impl std::hash::Hash + std::fmt::Debug,
    cmap: omp::colormap::Colormap,
    legend_pos: theme::LegendPos,
    custom: Option<(f32, f32)>,
    (lo, hi): (f32, f32),
    unit: &super::viewkit::UnitSel,
) -> LegendEdit {
    let mut edit = LegendEdit::default();
    ui.set_min_width(196.0);
    ui.label(theme::semibold("Field legend").size(12.0));
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.label("Color map");
        egui::ComboBox::from_id_salt(salt).selected_text(cmap.label()).width(116.0).show_ui(ui, |ui| {
            for c in omp::colormap::Colormap::ALL {
                if ui.selectable_label(cmap == c, c.label()).clicked() {
                    edit.cmap = Some(c);
                }
            }
        });
    });
    ui.horizontal(|ui| {
        ui.label("Position");
        for (pos, label) in [(theme::LegendPos::Bottom, "Bottom"), (theme::LegendPos::Right, "Right")] {
            if ui.selectable_label(legend_pos == pos, label).clicked() {
                edit.pos = Some(pos);
            }
        }
    });
    ui.separator();
    let mut auto = custom.is_none();
    if ui.checkbox(&mut auto, "Auto range").changed() {
        edit.range = Some(if auto { None } else { Some((lo, hi.max(lo + 1e-6))) });
    }
    if !auto {
        let (rlo, rhi) = custom.unwrap_or((lo, hi));
        let (mut dlo, mut dhi) = (unit.v(rlo as f64), unit.v(rhi as f64));
        let step = ((dhi - dlo).abs() * 0.01).max(1e-6);
        let suffix = if unit.shown.is_empty() { String::new() } else { format!(" [{}]", unit.shown) };
        let mut changed = false;
        for (label, v) in [("Min", &mut dlo), ("Max", &mut dhi)] {
            ui.horizontal(|ui| {
                ui.label(format!("{label}{suffix}"));
                changed |= ui.add(egui::DragValue::new(v).speed(step).max_decimals(4)).changed();
            });
        }
        if changed && unit.a.abs() > 1e-30 {
            let rlo = ((dlo - unit.b) / unit.a) as f32;
            let rhi = (((dhi - unit.b) / unit.a) as f32).max(rlo + 1e-6);
            edit.range = Some(Some((rlo, rhi)));
        }
    }
    edit
}

/// WCAG relative luminance.
fn luminance(c: Color32) -> f32 {
    let f = |v: u8| {
        let v = v as f32 / 255.0;
        if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) }
    };
    0.2126 * f(c.r()) + 0.7152 * f(c.g()) + 0.0722 * f(c.b())
}

/// `col` darkened as far as needed for a contrast of 4.5 against the light background `bg`.
fn readable_on_light(col: Color32, bg: Color32) -> Color32 {
    let limit = (luminance(bg) + 0.05) / 4.5 - 0.05;
    let mut c = Color32::from_rgb(col.r(), col.g(), col.b());
    while luminance(c) > limit && c != Color32::BLACK {
        let d = |v: u8| (v as u32 * 9 / 10) as u8;
        c = Color32::from_rgb(d(c.r()), d(c.g()), d(c.b()));
    }
    c
}

fn draw_labels_cached(
    painter: &egui::Painter,
    view: Rect,
    frame_key: u64,
    labels: &[(Pos2, String, Color32)],
    dark: bool,
    cache: &mut Option<LabelCache>,
) {
    if labels.is_empty() {
        *cache = None;
        return;
    }
    let bg = theme::scrim_fill(dark);
    let pad = 2.0;
    let hit = cache.as_ref().is_some_and(|c| c.key == frame_key && c.dark == dark && c.rect == view);
    if !hit {
        // Label colors are chosen for the dark viewport; on the light one they are darkened until readable.
        let ink = |c: Color32| if dark { c } else { readable_on_light(c, theme::vp_bg(false)) };
        let mut items: Vec<_> = labels
            .iter()
            .map(|(p, t, c)| (*p, t.clone(), painter.layout_no_wrap(t.clone(), FontId::proportional(12.0), *c), ink(*c)))
            .collect();
        items.sort_by(|a, b| a.0.x.total_cmp(&b.0.x).then(a.0.y.total_cmp(&b.0.y)));
        let bounds = view.shrink(2.0);
        let mut placed_rects: Vec<Rect> = Vec::with_capacity(items.len());
        let mut out = Vec::with_capacity(items.len());
        for (anchor, text, galley, col) in items {
            let size = galley.size() + Vec2::splat(2.0 * pad);
            let try_at = |tl: Pos2| -> Option<Rect> {
                let r = Rect::from_min_size(tl, size);
                (bounds.contains_rect(r) && !placed_rects.iter().any(|q| q.intersects(r.expand(1.0)))).then_some(r)
            };
            let base = anchor + Vec2::new(6.0, -6.0 - size.y);
            let mut spot = try_at(base);
            let mut ring = 1;
            while spot.is_none() && ring <= 40 {
                let rad = 10.0 + 12.0 * ring as f32;
                let n = 8 + 4 * ring;
                for k in 0..n {
                    let a = -std::f32::consts::FRAC_PI_4 + std::f32::consts::TAU * k as f32 / n as f32;
                    let c = anchor + Vec2::new(a.cos() * (rad + size.x * 0.5), a.sin() * (rad * 0.6 + size.y * 0.5));
                    if let Some(r) = try_at(c - size * 0.5) {
                        spot = Some(r);
                        break;
                    }
                }
                ring += 1;
            }
            let r = spot.unwrap_or_else(|| Rect::from_min_size(base, size));
            placed_rects.push(r);
            out.push((anchor, r, text, col));
        }
        *cache = Some(LabelCache { key: frame_key, dark, rect: view, placed: out });
    }
    let Some(c) = cache.as_ref() else { return };
    for (anchor, r, text, col) in &c.placed {
        let near = Pos2::new(anchor.x.clamp(r.left(), r.right()), anchor.y.clamp(r.top(), r.bottom()));
        if near.distance(*anchor) > 8.0 {
            let lc = col.gamma_multiply(0.75);
            painter.line_segment([*anchor, near], Stroke::new(1.0, lc));
            painter.circle_filled(*anchor, 2.0, lc);
        }
        painter.rect_filled(*r, 3.0, bg);
        let galley = painter.layout_no_wrap(text.clone(), FontId::proportional(12.0), *col);
        painter.galley(r.min + Vec2::splat(pad), galley, *col);
    }
}

/// Smooth-shaded cylinder segment between `a` and `b` with per-end vertex colors and normalized scalar values.
fn append_graded_tube(
    rs: &mut RenderScene,
    a: [f64; 3],
    b: [f64; 3],
    r: f64,
    col_a: Color32,
    col_b: Color32,
    val_a: f32,
    val_b: f32,
    comp: u32,
    mat: Option<(f32, f32)>,
    ns: usize,
) {
    let d = sub(b, a);
    let l = dot(d, d).sqrt();
    if l < 1e-12 {
        return;
    }
    let e = [d[0] / l, d[1] / l, d[2] / l];
    let h = if e[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
    let u = norm(cross(e, h));
    let v = cross(e, u);
    let ring = |i: usize| {
        let th = std::f64::consts::TAU * i as f64 / ns as f64;
        add(scale(u, th.cos()), scale(v, th.sin()))
    };
    let at = |c: [f64; 3], n: [f64; 3]| add(c, scale(n, r));
    for i in 0..ns {
        let (n0, n1) = (ring(i), ring(i + 1));
        let (v0, v1, v2, v3) = (at(a, n0), at(a, n1), at(b, n1), at(b, n0));
        rs.tris.push(WorldTri {
            v: [v0, v1, v2],
            n: [n0, n1, n1],
            col: [col_a, col_a, col_b],
            val: [val_a, val_a, val_b],
            mat,
            comp,
            shade: true,
            raw: false,
            blend: false,
            look: u32::MAX,
            tex: u32::MAX,
            no_shadow: false,
        });
        rs.tris.push(WorldTri {
            v: [v0, v2, v3],
            n: [n0, n1, n0],
            col: [col_a, col_b, col_b],
            val: [val_a, val_b, val_b],
            mat,
            comp,
            shade: true,
            raw: false,
            blend: false,
            look: u32::MAX,
            tex: u32::MAX,
            no_shadow: false,
        });
    }
}

/// Appends an analytic sphere (ray-traced per pixel on GPU and CPU), falling back to a clipped
/// octahedron when the sphere reaches the camera near plane.
fn append_sphere_or_octahedron(
    rs: &mut RenderScene,
    cam: &Cam,
    lod: bool,
    c: [f64; 3],
    r: f64,
    col: Color32,
    comp: u32,
) {
    if lod {
        let z = dot(sub(c, cam.eye), cam.f);
        if z + r < NEAR {
            return;
        }
        if z - r >= NEAR {
            rs.spheres.push(WorldSphere {
                center: c,
                radius: r,
                q: [1.0, 0.0, 0.0, 0.0],
                colors: [col; 2],
                comp,
                look: u32::MAX,
            });
            return;
        }
    } else {
        rs.spheres.push(WorldSphere {
            center: c,
            radius: r,
            q: [1.0, 0.0, 0.0, 0.0],
            colors: [col; 2],
            comp,
            look: u32::MAX,
        });
        return;
    }
    let px = [c[0] + r, c[1], c[2]];
    let nx = [c[0] - r, c[1], c[2]];
    let py = [c[0], c[1] + r, c[2]];
    let ny = [c[0], c[1] - r, c[2]];
    let pz = [c[0], c[1], c[2] + r];
    let nz = [c[0], c[1], c[2] - r];
    for (a, b) in [(px, py), (py, nx), (nx, ny), (ny, px)] {
        let n1 = cross(sub(b, a), sub(pz, a));
        rs.tris.push(WorldTri {
            v: [a, b, pz],
            n: [n1; 3],
            col: [col; 3],
            val: [f32::NAN; 3],
            mat: None,
            comp,
            shade: true,
            raw: false,
            blend: false,
            look: u32::MAX,
            tex: u32::MAX,
            no_shadow: false,
        });
        let n2 = cross(sub(a, b), sub(nz, b));
        rs.tris.push(WorldTri {
            v: [b, a, nz],
            n: [n2; 3],
            col: [col; 3],
            val: [f32::NAN; 3],
            mat: None,
            comp,
            shade: true,
            raw: false,
            blend: false,
            look: u32::MAX,
            tex: u32::MAX,
            no_shadow: false,
        });
    }
}

/// One frame of the scripted scene check (`OMP_SCENE_BASELINE`, see `scene_baseline.rs`): the projected scene
/// of one of two fixed cameras ([`omp::render::baseline`]), handed to `hash`, and its software rendering at `w` x `h`.
/// When `dark` is true, renders over the dark theme viewport background with high-contrast label ink.
pub(super) fn baseline_frame(
    visuals: &[Visual],
    snap: &Snapshot,
    variant: u8,
    w: usize,
    h: usize,
    dark: bool,
    hash: &mut dyn FnMut(&Scene),
) -> egui::ColorImage {
    let mut b = omp::render::baseline::baseline_scene(visuals, snap, variant, w, h, true);
    let bg = if dark {
        for (_, _, c) in &mut b.scene.labels {
            if *c == Color32::BLACK {
                *c = Color32::WHITE;
            }
        }
        theme::vp_bg(true)
    } else {
        b.bg
    };
    let sc = project(&b.scene, &b.cam);
    hash(&sc);
    zbuffer_image(&sc, Pos2::ZERO, w, h, 1.0, bg, bg, false).0
}

/// [`baseline_frame`] for one 3D magnetics case of the scene check ([`omp::render::baseline::mag_cases`]).
pub(super) fn baseline_mag_frame(
    scenario: &omp::render::baseline::MagScenario,
    case: &omp::render::baseline::MagCase,
    variant: u8,
    w: usize,
    h: usize,
    dark: bool,
    hash: &mut dyn FnMut(&Scene),
) -> Option<egui::ColorImage> {
    let mut b = omp::render::baseline::mag_case_scene(scenario, case, variant, w, h, true)?;
    let bg = if dark {
        for (_, _, c) in &mut b.scene.labels {
            if *c == Color32::BLACK {
                *c = Color32::WHITE;
            }
        }
        theme::vp_bg(true)
    } else {
        b.bg
    };
    let sc = project(&b.scene, &b.cam);
    hash(&sc);
    Some(zbuffer_image(&sc, Pos2::ZERO, w, h, 1.0, bg, bg, false).0)
}

// ---- GPU-retained static rigid-body & incremental soil-tile builders ------------------------------------------------

fn visuals_geom_key(visuals: &[Visual]) -> u64 {
    let mut k = KeyHasher { h: 0x6A09_E667_F3BC_C908, seen: HashSet::new() };
    k.u64(visuals.len() as u64);
    for v in visuals {
        match v {
            Visual::Body { id, comp, shape, dims, offset, surf, .. } => {
                k.u64(1);
                k.u64(*id as u64);
                k.u64(*comp as u64);
                k.u64(*shape as u64);
                k.pod(dims);
                k.pod(offset);
                if let Some(s) = surf {
                    k.u64(Arc::as_ptr(s) as usize as u64);
                    k.u64(s.verts.len() as u64);
                    k.u64(s.tris.len() as u64);
                } else {
                    k.u64(0);
                }
            }
            Visual::Floor { height, size } => {
                k.u64(2);
                k.f64(*height);
                k.f64(*size);
            }
            Visual::Terrain { comp, dynamic, x0, y0, dx, dy, nx, ny, heights, base, deformable } => {
                k.u64(7);
                k.u64(*comp as u64);
                k.u64(dynamic.map(|d| d as u64).unwrap_or(u64::MAX));
                for x in [*x0, *y0, *dx, *dy, *base] {
                    k.f64(x);
                }
                k.u64(*nx as u64);
                k.u64(*ny as u64);
                k.u64(Arc::as_ptr(heights) as usize as u64);
                k.u64(heights.len() as u64);
                k.u64(*deformable as u64);
            }
            Visual::Mesh { comp, .. } => {
                k.u64(3);
                k.u64(*comp as u64);
            }
            Visual::Link { comp, .. } => {
                k.u64(4);
                k.u64(*comp as u64);
            }
            Visual::Joint { comp, .. } => {
                k.u64(5);
                k.u64(*comp as u64);
            }
            Visual::Marker { comp, .. } => {
                k.u64(6);
                k.u64(*comp as u64);
            }
            Visual::Particles { comp, .. } => {
                k.u64(8);
                k.u64(*comp as u64);
            }
            Visual::Glyph { comp, .. } => {
                k.u64(9);
                k.u64(*comp as u64);
            }
            Visual::Valvetrain { comp, .. } => {
                k.u64(10);
                k.u64(*comp as u64);
            }
            Visual::GearMesh { body, comp, surf, .. } => {
                k.u64(11);
                k.u64(*body as u64);
                k.u64(*comp as u64);
                k.u64(Arc::as_ptr(surf) as usize as u64);
                k.u64(surf.verts.len() as u64);
                k.u64(surf.tris.len() as u64);
            }
        }
    }
    k.h
}

fn body_box_char_size(dx: f64, dy: f64, dz: f64) -> f64 {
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

fn shade_rgb_u8(c: Color32, k: f32) -> Color32 {
    let [r, g, b, a] = c.to_srgba_unmultiplied();
    let s = |u: u8| ((u as f32 * k).round().clamp(0.0, 255.0)) as u8;
    Color32::from_rgba_unmultiplied(s(r), s(g), s(b), a)
}

fn make_body_transform(
    rel_pos: [f64; 3],
    q: [f64; 4],
    col: Color32,
    mat: Option<(f32, f32)>,
    pick_id: u32,
) -> BodyTransform {
    let ql2 = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
    let qn = if ql2 > 1e-24 {
        let inv = ql2.sqrt().recip();
        [q[0] * inv, q[1] * inv, q[2] * inv, q[3] * inv]
    } else {
        [1.0, 0.0, 0.0, 0.0]
    };
    let c0 = qrot(qn, [1.0, 0.0, 0.0]);
    let c1 = qrot(qn, [0.0, 1.0, 0.0]);
    let c2 = qrot(qn, [0.0, 0.0, 1.0]);
    let model_mat = [
        [c0[0] as f32, c0[1] as f32, c0[2] as f32, 0.0],
        [c1[0] as f32, c1[1] as f32, c1[2] as f32, 0.0],
        [c2[0] as f32, c2[1] as f32, c2[2] as f32, 0.0],
        [rel_pos[0] as f32, rel_pos[1] as f32, rel_pos[2] as f32, 1.0],
    ];
    let normal_mat = [
        [c0[0] as f32, c0[1] as f32, c0[2] as f32, 0.0],
        [c1[0] as f32, c1[1] as f32, c1[2] as f32, 0.0],
        [c2[0] as f32, c2[1] as f32, c2[2] as f32, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let [r, g, b, a] = col.to_srgba_unmultiplied();
    let tint = [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, a as f32 / 255.0];
    let mat_params = match mat {
        Some((m, rough)) => [m, rough, 1.0, 0.0],
        None => [0.0, 0.0, 0.0, 0.0],
    };
    BodyTransform { model_mat, normal_mat, tint, mat_params, meta: [pick_id, 0, 0, 0] }
}

fn make_static_transform(rel_pos: [f64; 3], col: Color32, pick_id: u32) -> BodyTransform {
    let [r, g, b, a] = col.to_srgba_unmultiplied();
    BodyTransform {
        model_mat: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [rel_pos[0] as f32, rel_pos[1] as f32, rel_pos[2] as f32, 1.0],
        ],
        normal_mat: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        tint: [r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, a as f32 / 255.0],
        mat_params: [0.0, 0.0, 0.0, 0.0],
        meta: [pick_id, 0, 0, 0],
    }
}

fn append_ground_grid(rs: &mut RenderScene, bounds: ([f64; 3], [f64; 3]), target: [f64; 3], dark: bool) {
    let (lo, hi) = bounds;
    let ext = (hi[0] - lo[0]).max(hi[1] - lo[1]).max(hi[2] - lo[2]).max(0.05);
    let step = 10f64.powf((ext / 4.0).log10().floor());
    let zg = lo[2].min(0.0);
    let n = ((ext * 1.5) / step).ceil().min(60.0) as i32;
    let gc = if dark {
        Color32::from_rgba_unmultiplied(255, 255, 255, 16).to_srgba_unmultiplied()
    } else {
        Color32::from_rgba_unmultiplied(0, 0, 0, 22).to_srgba_unmultiplied()
    };
    let cx = (target[0] / step).round() * step;
    let cy = (target[1] / step).round() * step;
    let span = n as f64 * step;
    rs.segs.reserve((2 * n as usize + 1) * 2 + 3);
    for i in -n..=n {
        let x = cx + i as f64 * step;
        let y = cy + i as f64 * step;
        rs.segs.push(WorldSeg { a: [x, cy - span, zg], b: [x, cy + span, zg], half: 0.5, rgba: gc, id: u32::MAX });
        rs.segs.push(WorldSeg { a: [cx - span, y, zg], b: [cx + span, y, zg], half: 0.5, rgba: gc, id: u32::MAX });
    }
    let al = step;
    rs.segs.push(WorldSeg { a: [0.0; 3], b: [al, 0.0, 0.0], half: 1.0, rgba: [220, 70, 70, 255], id: u32::MAX });
    rs.segs.push(WorldSeg { a: [0.0; 3], b: [0.0, al, 0.0], half: 1.0, rgba: [70, 190, 70, 255], id: u32::MAX });
    rs.segs.push(WorldSeg { a: [0.0; 3], b: [0.0, 0.0, al], half: 1.0, rgba: [80, 120, 230, 255], id: u32::MAX });
}

fn soil_cell_span(origin: f64, lo: f64, hi: f64, dx: f64, n: usize) -> (usize, usize) {
    let mut c0 = ((lo - origin) / dx - 0.5).floor() as isize + 1;
    let mut c1 = ((hi - origin) / dx + 0.5).ceil() as isize - 1;
    c0 = c0.clamp(0, n as isize);
    c1 = c1.clamp(0, n as isize);
    while c0 > 0 && origin + (c0 as f64 - 0.5) * dx > lo {
        c0 -= 1;
    }
    while (c0 as usize) < n && origin + (c0 as f64 + 0.5) * dx <= lo {
        c0 += 1;
    }
    while (c1 as usize) < n && origin + (c1 as f64 + 0.5) * dx < hi {
        c1 += 1;
    }
    while c1 > 0 && origin + (c1 as f64 - 0.5) * dx >= hi {
        c1 -= 1;
    }
    (c0 as usize, (c1 as usize).max(c0 as usize))
}

#[inline]
fn push_retained_quad(out: &mut Vec<RetainedVert>, v: [[f32; 3]; 4], n: [[f32; 3]; 4], color: [u8; 4]) {
    out.push(RetainedVert { pos: v[0], normal: n[0], color });
    out.push(RetainedVert { pos: v[1], normal: n[1], color });
    out.push(RetainedVert { pos: v[2], normal: n[2], color });
    out.push(RetainedVert { pos: v[0], normal: n[0], color });
    out.push(RetainedVert { pos: v[2], normal: n[2], color });
    out.push(RetainedVert { pos: v[3], normal: n[3], color });
}

fn build_box_mesh(dims: [f64; 3]) -> (Vec<RetainedVert>, f64) {
    let h = [(dims[0] * 0.5) as f32, (dims[1] * 0.5) as f32, (dims[2] * 0.5) as f32];
    let c = |sx: f32, sy: f32, sz: f32| [sx * h[0], sy * h[1], sz * h[2]];
    let faces: [([[f32; 3]; 4], [f32; 3]); 6] = [
        ([c(-1., -1., -1.), c(1., -1., -1.), c(1., 1., -1.), c(-1., 1., -1.)], [0.0, 0.0, -1.0]),
        ([c(-1., -1., 1.), c(1., -1., 1.), c(1., 1., 1.), c(-1., 1., 1.)], [0.0, 0.0, 1.0]),
        ([c(-1., -1., -1.), c(1., -1., -1.), c(1., -1., 1.), c(-1., -1., 1.)], [0.0, -1.0, 0.0]),
        ([c(-1., 1., -1.), c(1., 1., -1.), c(1., 1., 1.), c(-1., 1., 1.)], [0.0, 1.0, 0.0]),
        ([c(-1., -1., -1.), c(-1., 1., -1.), c(-1., 1., 1.), c(-1., -1., 1.)], [-1.0, 0.0, 0.0]),
        ([c(1., -1., -1.), c(1., 1., -1.), c(1., 1., 1.), c(1., -1., 1.)], [1.0, 0.0, 0.0]),
    ];
    let mut out = Vec::with_capacity(36);
    for (v, n) in faces {
        push_retained_quad(&mut out, v, [n; 4], [255, 255, 255, 255]);
    }
    let rad = 0.5 * dot(dims, dims).sqrt();
    (out, rad)
}

fn build_cylinder_mesh(dims: [f64; 3]) -> (Vec<RetainedVert>, f64) {
    let (rr, h, ax) = (dims[0], dims[1] * 0.5, dims[2] as usize);
    let map = |v: [f64; 3]| -> [f32; 3] {
        let m = match ax {
            0 => [v[2], v[0], v[1]],
            1 => [v[1], v[2], v[0]],
            _ => v,
        };
        [m[0] as f32, m[1] as f32, m[2] as f32]
    };
    const NS: usize = 32;
    let pt = |i: usize, z: f64| {
        let th = std::f64::consts::TAU * i as f64 / NS as f64;
        map([rr * th.cos(), rr * th.sin(), z])
    };
    let nrm = |i: usize| {
        let th = std::f64::consts::TAU * i as f64 / NS as f64;
        map([th.cos(), th.sin(), 0.0])
    };
    let cap_top_c = map([0.0, 0.0, h]);
    let cap_bot_c = map([0.0, 0.0, -h]);
    let cap_top_n = map([0.0, 0.0, 1.0]);
    let cap_bot_n = map([0.0, 0.0, -1.0]);
    let mut out = Vec::with_capacity(NS * 12);
    for i in 0..NS {
        let band = if (i * 8 / NS) % 2 == 0 { [255, 255, 255, 255] } else { [217, 217, 217, 255] };
        push_retained_quad(
            &mut out,
            [pt(i, -h), pt(i + 1, -h), pt(i + 1, h), pt(i, h)],
            [nrm(i), nrm(i + 1), nrm(i + 1), nrm(i)],
            band,
        );
        out.push(RetainedVert { pos: cap_top_c, normal: cap_top_n, color: band });
        out.push(RetainedVert { pos: pt(i, h), normal: cap_top_n, color: band });
        out.push(RetainedVert { pos: pt(i + 1, h), normal: cap_top_n, color: band });
        out.push(RetainedVert { pos: cap_bot_c, normal: cap_bot_n, color: band });
        out.push(RetainedVert { pos: pt(i + 1, -h), normal: cap_bot_n, color: band });
        out.push(RetainedVert { pos: pt(i, -h), normal: cap_bot_n, color: band });
    }
    let rad = (rr * rr + h * h).sqrt();
    (out, rad)
}

fn build_ellipsoid_mesh(s: [f64; 3]) -> (Vec<RetainedVert>, f64) {
    let sx = s[0].abs().max(1e-9);
    let sy = s[1].abs().max(1e-9);
    let sz = s[2].abs().max(1e-9);
    const NU: usize = 32;
    const NV: usize = 16;
    let loc = |i: usize, j: usize| {
        let th = std::f64::consts::TAU * i as f64 / NU as f64;
        let ph = std::f64::consts::PI * j as f64 / NV as f64;
        [ph.sin() * th.cos(), ph.sin() * th.sin(), ph.cos()]
    };
    let pt = |i: usize, j: usize| {
        let u = loc(i, j);
        [(sx * u[0]) as f32, (sy * u[1]) as f32, (sz * u[2]) as f32]
    };
    let nrm = |i: usize, j: usize| {
        let u = loc(i, j);
        let nn = norm([u[0] / sx, u[1] / sy, u[2] / sz]);
        [nn[0] as f32, nn[1] as f32, nn[2] as f32]
    };
    let mut out = Vec::with_capacity(NU * NV * 6);
    for i in 0..NU {
        for j in 0..NV {
            let band = if (i * 4 / NU + j * 2 / NV) % 2 == 0 { [255, 255, 255, 255] } else { [209, 209, 209, 255] };
            push_retained_quad(
                &mut out,
                [pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1)],
                [nrm(i, j), nrm(i + 1, j), nrm(i + 1, j + 1), nrm(i, j + 1)],
                band,
            );
        }
    }
    let rad = sx.max(sy).max(sz);
    (out, rad)
}

fn build_trisurf_mesh(s: &TriSurf) -> (Vec<RetainedVert>, f64) {
    let pos64: Vec<[f64; 3]> = s.verts.iter().map(|v| [v[0] as f64, v[1] as f64, v[2] as f64]).collect();
    let rad = pos64.iter().map(|v| dot(*v, *v)).fold(0.0, f64::max).sqrt();
    let cn = corner_normals(&pos64, &s.tris);
    let mut out = Vec::with_capacity(s.tris.len() * 3);
    for (t, n) in s.tris.iter().zip(&cn) {
        if t.iter().any(|&k| (k as usize) >= s.verts.len()) {
            continue;
        }
        for m in 0..3 {
            let v = s.verts[t[m] as usize];
            out.push(RetainedVert {
                pos: v,
                normal: [n[m][0] as f32, n[m][1] as f32, n[m][2] as f32],
                color: [255, 255, 255, 255],
            });
        }
    }
    (out, rad)
}

fn build_floor_mesh(size: f64) -> (Vec<RetainedVert>, f64) {
    let s = size as f32;
    let up = [0.0, 0.0, 1.0];
    let mut out = Vec::with_capacity(6);
    push_retained_quad(
        &mut out,
        [[-s, -s, 0.0], [s, -s, 0.0], [s, s, 0.0], [-s, s, 0.0]],
        [up; 4],
        [255, 255, 255, 255],
    );
    (out, size.abs() * std::f64::consts::SQRT_2)
}

fn build_static_terrain_mesh(dx: f64, dy: f64, nx: usize, ny: usize, heights: &[f32]) -> (Vec<RetainedVert>, f64) {
    let mut out = Vec::with_capacity((nx - 1) * (ny - 1) * 6);
    let pt = |i: usize, j: usize| [i as f64 * dx, j as f64 * dy, heights[j * nx + i] as f64];
    let mut push_tri = |a: [f64; 3], b: [f64; 3], c: [f64; 3]| {
        let nn = norm(cross(sub(b, a), sub(c, a)));
        let nf = [nn[0] as f32, nn[1] as f32, nn[2] as f32];
        for p in [a, b, c] {
            out.push(RetainedVert {
                pos: [p[0] as f32, p[1] as f32, p[2] as f32],
                normal: nf,
                color: [255, 255, 255, 255],
            });
        }
    };
    for j in 0..ny - 1 {
        for i in 0..nx - 1 {
            let (a, b, c, d) = (pt(i, j), pt(i + 1, j), pt(i + 1, j + 1), pt(i, j + 1));
            push_tri(a, b, c);
            push_tri(a, c, d);
        }
    }
    let sx = (nx as f64 - 1.0) * dx;
    let sy = (ny as f64 - 1.0) * dy;
    let rad = (sx * sx + sy * sy).sqrt();
    (out, rad)
}

fn build_soil_tile_mesh(
    dx: f64,
    base: f64,
    n: usize,
    i_lo: usize,
    i_hi: usize,
    j_lo: usize,
    j_hi: usize,
    h: &[f32],
) -> (Vec<RetainedVert>, f64) {
    let z = |i: usize, j: usize| h[j * (n + 1) + i] as f64;
    let sand_col = |hv: f64| -> [u8; 4] {
        let s = ((base - hv) / 0.12).clamp(0.0, 1.0) as f32;
        [(196.0 - 90.0 * s) as u8, (172.0 - 90.0 * s) as u8, (124.0 - 70.0 * s) as u8, 255]
    };
    let flat_col = sand_col(base);
    let up = [0.0f32, 0.0, 1.0];
    let sx = (i_hi - i_lo) as f64 * dx;
    let sy = (j_hi - j_lo) as f64 * dx;

    let mut max_dz = 0.0f64;
    let mut all_flat = true;
    for j in j_lo..=j_hi {
        for i in i_lo..=i_hi {
            let dz = (z(i, j) - base).abs();
            if dz >= 5e-4 {
                all_flat = false;
                max_dz = max_dz.max(dz);
            }
        }
    }
    let rad = (0.25 * (sx * sx + sy * sy) + max_dz * max_dz).sqrt().max(dx);

    if all_flat {
        let (xa, xb, ya, yb) = (
            (i_lo as f64 * dx) as f32,
            (i_hi as f64 * dx) as f32,
            (j_lo as f64 * dx) as f32,
            (j_hi as f64 * dx) as f32,
        );
        let mut out = Vec::with_capacity(6);
        push_retained_quad(&mut out, [[xa, ya, 0.0], [xb, ya, 0.0], [xb, yb, 0.0], [xa, yb, 0.0]], [up; 4], flat_col);
        return (out, rad);
    }

    let mut out = Vec::with_capacity((i_hi - i_lo) * (j_hi - j_lo) * 6);
    let p = |i: usize, j: usize| [i as f64 * dx, j as f64 * dx, z(i, j) - base];
    let flat = |i: usize, j: usize| {
        [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)].iter().all(|&(a, b)| (z(a, b) - base).abs() < 5e-4)
    };
    let push_tri = |out: &mut Vec<RetainedVert>, a: [f64; 3], b: [f64; 3], c: [f64; 3], col: [u8; 4]| {
        let nn = norm(cross(sub(b, a), sub(c, a)));
        let nf = [nn[0] as f32, nn[1] as f32, nn[2] as f32];
        for pt in [a, b, c] {
            out.push(RetainedVert { pos: [pt[0] as f32, pt[1] as f32, pt[2] as f32], normal: nf, color: col });
        }
    };
    for j in j_lo..j_hi {
        let mut i = i_lo;
        while i < i_hi {
            if flat(i, j) {
                let s0 = i;
                while i < i_hi && flat(i, j) {
                    i += 1;
                }
                let (xa, xb, ya, yb) = (
                    (s0 as f64 * dx) as f32,
                    (i as f64 * dx) as f32,
                    (j as f64 * dx) as f32,
                    ((j + 1) as f64 * dx) as f32,
                );
                push_retained_quad(
                    &mut out,
                    [[xa, ya, 0.0], [xb, ya, 0.0], [xb, yb, 0.0], [xa, yb, 0.0]],
                    [up; 4],
                    flat_col,
                );
                continue;
            }
            let (a, b, c, d) = (p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1));
            let cc = sand_col(base + (a[2] + b[2] + c[2] + d[2]) * 0.25);
            push_tri(&mut out, a, b, c, cc);
            push_tri(&mut out, a, c, d, cc);
            i += 1;
        }
    }
    (out, rad)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_stay_readable_on_the_light_viewport() {
        let bg = Color32::from_gray(0xF6);
        for col in [Color32::from_rgb(0x66, 0xE0, 0xF0), Color32::YELLOW, Color32::WHITE, Color32::from_gray(40)] {
            let c = readable_on_light(col, bg);
            assert!((luminance(bg) + 0.05) / (luminance(c) + 0.05) >= 4.5, "{col:?} -> {c:?}");
        }
        assert_eq!(readable_on_light(Color32::BLACK, bg), Color32::BLACK);
    }
}
