//! Detached Geometry Editor window (`GeomDim::D1` / `D2` / `D3`):
//! - Left rail: project geometry assets, +New 1D/2D/3D, Duplicate, Delete (with confirmation),
//!   async CAD/Mesh import, and Used-by links (including referencing 3D profile assets)
//! - Step 1 (Setup): parametric feature stack (`ParamNum` with `[param]` expressions & units),
//!   multi-region tags, and `GeomInterfaceDef` selector rules with Step 1 gizmos & picking
//! - Step 2 (Meshing & Node Overrides, optional): `ElemShape` / preset & sizing / quality
//!   diagnostics, debounced 300 ms cancellable background mesher, and Click / Brush / Box-Select
//!   interface node overrides
//! - Right viewport: `View3D` (`CadPreview` + `Mesh` + perspective/ortho) for 3D/1D, or embedded 2D
//!   orthographic sketch/mesh canvas reusing `geom2d_editor.rs` helpers for 2D.

use super::canvas::Selection;
use super::doc::Doc;
use super::geom2d_editor::{
    Canvas2DState, draw_grid_axes, draw_sketch_guides, fit_bounds, s2w, snap_pt, w2s,
};
use super::icons::{self, Icon, ui as ic};
use super::numfield;
use super::props::{self, ExprCtx, expr_edit, num_edit};
use super::render_export::RenderExport;
use super::solidcraft_ui::{self, ConvertMode};
use super::theme;
use super::view3d::{CadPreview, DrawOpts, Field, PickEntityKind, PickSubId, View3D};
use super::viewkit;
use super::{View, detach};
use eframe::egui::{
    self, Align, Color32, CornerRadius, FontId, Layout, Pos2, Rect, RichText, Sense, Stroke, StrokeKind, UiBuilder,
    Vec2, ViewportCommand, pos2, vec2,
};
use omp::assemble::{NodeSrc, Visual};
use omp::fe::{ElemShape, Mesh, Plane, select::DEFAULT_CREASE_ANGLE, select::DEFAULT_TANGENT_ANGLE};
use omp::geom::convert;
use omp::geom::eval::{EvalOutcome, case_env, eval_asset_cached};
use omp::geom::mesh::{
    ResolvedInterface, auto_mesh_params, compute_mesh_quality, invalidate_mesh_cache,
    mesh_asset_ready_with_assets, mesh_asset_with_assets, record_node_override, resolve_interfaces,
};
use omp::geom::sync::{
    prune_dangling_geom_connections, rename_feature, rename_interface, rename_region,
    sync_geometries,
};
use omp::geom::watch::{
    GeomWatchState, WatchReloadEvent, count_watched_files, poll_watched_geometries, sync_stamps,
};
use omp::geom::{
    BoolOpOrMod, ExtrudeTarget, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeomOp,
    GeomSelector, GeometryAsset, ImportSource, MeshPreset, MeshQuality, MeshSpec, ParamEnv,
    ParamNum, ParamV2, ParamV3, RegionTag, sha256_hex, v2_num, v3_num,
};
use omp::geom2d::{P, Seg, Shape as G2Shape};
use omp::model::{GeometryUsage, Project};
use omp::run::Snapshot;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

/// Top-level 3-stage workflow ribbon in the Geometry Editor (CAD, Assembly, Meshing).
/// Defaults to [`GeomEditorStage::MeshingInterfaces`] so opening existing `GeometryAsset`s keeps
/// the familiar Setup/Meshing workflow.
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum GeomEditorStage {
    /// Stage 1: Parametric 2D constraint sketcher, B-Rep feature timeline, and Simulation Prep.
    SketchCad,
    /// Stage 2: Multi-part CAD assemblies, URDF/3MF/STL/OBJ import, materials, interference & Mate Migration Wizard.
    AssemblyMaterials,
    /// Stage 3: Existing OMP Geometry Asset setup, meshing, and persistent interface rules.
    #[default]
    MeshingInterfaces,
}

struct AsmMeshCache {
    key: u64,
    surfaces: Vec<(Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<Color32>, bool)>,
    bounds: Option<([f64; 3], [f64; 3])>,
}

/// Workspace state for Stage 2 (`2. Assembly, Joints & Materials`).
pub struct CadWorkspaceState {
    pub selected_asm: usize,
    pub selected_inst: Option<usize>,
    pub asm_status: String,
    pub asm_eval_cache: BTreeMap<String, omp_cad::EvaluatedSolid>,
    pub interference: Vec<omp_cad::InterferencePair>,
    pub mate_report: Option<omp_cad::MateMigrationReport>,
    pub new_joint_a: usize,
    pub new_joint_b: usize,
    pub mat_filter: String,
    pub confirm_convert: bool,
    pub convert_mode: ConvertMode,
    asm_mesh_cache: Option<AsmMeshCache>,
}

impl Default for CadWorkspaceState {
    fn default() -> Self {
        Self {
            selected_asm: 0,
            selected_inst: None,
            asm_status: String::new(),
            asm_eval_cache: BTreeMap::new(),
            interference: Vec::new(),
            mate_report: None,
            new_joint_a: 0,
            new_joint_b: 0,
            mat_filter: String::new(),
            confirm_convert: false,
            convert_mode: ConvertMode::Append,
            asm_mesh_cache: None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum GeomStep {
    #[default]
    Setup,
    Meshing,
}

#[derive(Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum GeomPickMode {
    #[default]
    None,
    PickFace,
    PickEdge,
    PickPoint,
    TangentChain,
    TangentEdge,
    PickFeatureEdges(u32),
}

#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum NodeEditMode {
    #[default]
    Click,
    Brush,
    BoxSelect,
}

type EvalJobHandle = (u64, Instant, Receiver<Result<Arc<EvalOutcome>, String>>, Arc<AtomicBool>);
type MeshJobHandle = (String, Instant, Receiver<Result<Arc<Mesh>, String>>, Arc<AtomicBool>);

enum ImportTarget {
    NewAsset { path: PathBuf, embed: bool },
    ReloadFeature { asset_id: u32, feat_id: u32, path: PathBuf, embed: bool },
}

type ImportJobHandle = (ImportTarget, Receiver<Result<Vec<u8>, String>>);

/// Synthetic component ID for the active FE mesh in Step 2 so it never collides with
/// project component IDs (or `BG_ID = u32::MAX - 1`) in `view3d.comp_appearances`.
const ACTIVE_MESH_COMP: u32 = u32::MAX - 2;

/// Opacity for ghosted full-model 3D preview geometry overlaid behind the active asset.
const MODEL_PREVIEW_OPACITY: f32 = 0.24;

struct MeshRenderCache {
    mesh_key: String,
    asset_name: String,
    node_edit: bool,
    color: [u8; 3],
    snap: Snapshot,
    visuals: Vec<Visual>,
    pick_points: Vec<([f64; 3], u32)>,
    bounds: Option<([f64; 3], [f64; 3])>,
}

struct MeshWithModelCache {
    mesh_key: String,
    asset_name: String,
    color: [u8; 3],
    preview_rev: u64,
    snap: Snapshot,
    visuals: Vec<Visual>,
}

struct Mesh2DCache {
    mesh_key: String,
    plane_hash: u64,
    polys: Vec<Vec<P>>,
    lines: Vec<[P; 2]>,
}

struct Step1GizmoCache {
    key: u64,
    hl_faces: Vec<u32>,
    hl_edges: Vec<u32>,
    hl_verts: Vec<u32>,
    lines3d: Vec<([f64; 3], [f64; 3], Color32)>,
    points: Vec<([f64; 3], Color32, f32)>,
}

struct PendingDeleteModal {
    asset_id: u32,
    name: String,
    usage: GeometryUsage,
}

pub struct GeomEditorState {
    pub stage: GeomEditorStage,
    /// Boxed to keep `GeomEditorState` / `Doc` stack footprint small.
    pub cad: Box<CadWorkspaceState>,
    /// Boxed to keep `GeomEditorState` / `Doc` stack footprint small while preserving
    /// direct deref field access for `solidcraft_ui`.
    pub solidcraft: Box<super::solidcraft_ui::SolidCraftWorkspace>,
    pub selected_asset: Option<u32>,
    pub step: GeomStep,
    pub selected_feature: Option<usize>,
    pub selected_iface: Option<String>,
    pub pick_mode: GeomPickMode,
    pub pick_angle: f64,
    pub show_edges: bool,
    pub show_vertices: bool,
    /// Overlay the full 3D model preview (translucent) alongside the geometry currently being edited.
    pub show_model_preview: bool,
    preview_ghost_rev: Option<u64>,
    pub(crate) preview_bounds: Option<([f64; 3], [f64; 3])>,
    pub node_edit: bool,
    pub node_edit_mode: NodeEditMode,
    /// `true` = Add nodes, `false` = Remove nodes.
    pub node_polarity: bool,
    pub brush_radius: f64,
    brush_radius_custom: bool,
    pub last_brush_pt: Option<[f64; 3]>,
    brush_dirty: bool,
    pub status: String,
    status_at: Option<Instant>,
    pub embed_imports: bool,
    pub watch: GeomWatchState,
    watch_rev: u64,
    watch_toast: Option<(String, bool, Instant)>,
    pub view3d: View3D,
    pub view2d: Canvas2DState,
    pub fit_requested: bool,
    /// True while dragging or typing inside the detached Geometry Editor viewport.
    pub interacting: bool,
    // Key memoization: skip recomputing hashes when (geom_rev, watch_rev, selected_asset, active_case) unchanged
    key_ctx: Option<(u64, u64, Option<u32>, usize)>,
    cached_eval_hash: u64,
    cached_mesh_key: String,
    // Step 1 debounced background evaluation cache
    eval_key: u64,
    eval_outcome: Option<Result<Arc<EvalOutcome>, String>>,
    last_good_eval: Option<Arc<EvalOutcome>>,
    eval_bounds_key: u64,
    eval_bounds: Option<([f64; 3], [f64; 3])>,
    eval_job: Option<EvalJobHandle>,
    eval_want: Option<(u64, Instant)>,
    eval_immediate: bool,
    // Async import file reader
    import_job: Option<ImportJobHandle>,
    // Step 2 debounced cancellable mesh worker
    mesh_job: Option<MeshJobHandle>,
    mesh_want: Option<(String, Instant)>,
    mesh_now: bool,
    mesh_failed: Option<(String, String)>,
    last_mesh_key: String,
    last_mesh: Option<Arc<Mesh>>,
    last_quality: Option<MeshQuality>,
    last_report: Option<omp::fe::quality::QualityReport>,
    /// Periodic-pair match results of the current mesh: (mesh pointer, pair count, name -> (pairs, max error) or error).
    last_periodic: Option<(usize, usize, Vec<(String, Result<(usize, f64), String>)>)>,
    /// Apply constraints, loads and material of a Nastran / Abaqus deck to the part bound to the imported mesh.
    apply_deck: bool,
    resolved_key: u64,
    resolved_ifaces: Vec<ResolvedInterface>,
    resolved_err: Option<String>,
    // Viewport caches
    mesh_render_cache: Option<MeshRenderCache>,
    mesh_with_model_cache: Option<MeshWithModelCache>,
    mesh_2d_cache: Option<Mesh2DCache>,
    outlines_2d_key: (u64, i32),
    outlines_2d: Vec<(Vec<P>, bool)>,
    gizmo_cache: Option<Step1GizmoCache>,
    pending_delete: Option<PendingDeleteModal>,
    /// Offline/high-res still render export dialog for Geometry Editor 3D views.
    pub render_export: RenderExport,
}

impl Default for GeomEditorState {
    fn default() -> Self {
        Self {
            stage: GeomEditorStage::MeshingInterfaces,
            cad: Box::new(CadWorkspaceState::default()),
            solidcraft: Box::new(super::solidcraft_ui::SolidCraftWorkspace::default()),
            selected_asset: None,
            step: GeomStep::Setup,
            selected_feature: None,
            selected_iface: None,
            pick_mode: GeomPickMode::None,
            pick_angle: DEFAULT_TANGENT_ANGLE,
            show_edges: true,
            show_vertices: true,
            show_model_preview: false,
            preview_ghost_rev: None,
            preview_bounds: None,
            node_edit: false,
            node_edit_mode: NodeEditMode::Click,
            node_polarity: true,
            brush_radius: 0.02,
            brush_radius_custom: false,
            last_brush_pt: None,
            brush_dirty: false,
            status: String::new(),
            status_at: None,
            embed_imports: true,
            watch: GeomWatchState::default(),
            watch_rev: 0,
            watch_toast: None,
            view3d: View3D {
                field: Field::None,
                show_glyphs: false,
                ..Default::default()
            },
            view2d: Canvas2DState::default(),
            fit_requested: true,
            interacting: false,
            key_ctx: None,
            cached_eval_hash: 0,
            cached_mesh_key: String::new(),
            eval_key: 0,
            eval_outcome: None,
            last_good_eval: None,
            eval_bounds_key: 0,
            eval_bounds: None,
            eval_job: None,
            eval_want: None,
            eval_immediate: true,
            import_job: None,
            mesh_job: None,
            mesh_want: None,
            mesh_now: false,
            mesh_failed: None,
            last_mesh_key: String::new(),
            last_mesh: None,
            last_quality: None,
            last_report: None,
            last_periodic: None,
            apply_deck: false,
            resolved_key: 0,
            resolved_ifaces: Vec::new(),
            resolved_err: None,
            mesh_render_cache: None,
            mesh_with_model_cache: None,
            mesh_2d_cache: None,
            outlines_2d_key: (0, 0),
            outlines_2d: Vec::new(),
            gizmo_cache: None,
            pending_delete: None,
            render_export: RenderExport::default(),
        }
    }
}

impl GeomEditorState {
    pub fn has_active_job(&self) -> bool {
        self.mesh_job.is_some()
            || self.mesh_want.is_some()
            || self.eval_job.is_some()
            || self.eval_want.is_some()
            || self.import_job.is_some()
    }

    pub fn cancel_mesh_jobs(&mut self) {
        if let Some(j) = &self.mesh_job {
            j.3.store(true, Ordering::Relaxed);
        }
        self.mesh_job = None;
        self.mesh_want = None;
        self.mesh_now = false;
    }

    pub fn cancel_eval_jobs(&mut self) {
        if let Some(j) = &self.eval_job {
            j.3.store(true, Ordering::Relaxed);
        }
        self.eval_job = None;
        self.eval_want = None;
    }

    pub fn cancel_jobs(&mut self) {
        self.cancel_mesh_jobs();
        self.cancel_eval_jobs();
        self.import_job = None;
    }

    pub fn set_status(&mut self, msg: impl Into<String>) {
        self.status = msg.into();
        self.status_at = Some(Instant::now());
    }

    pub fn clear_status(&mut self) {
        self.status.clear();
        self.status_at = None;
    }

    /// Invalidates cached evaluation, mesh, interface resolution, and viewport data after an
    /// external watched geometry file reloads from disk.
    pub fn invalidate_for_watch_reload(&mut self) {
        self.watch_rev = self.watch_rev.wrapping_add(1);
        self.cancel_eval_jobs();
        self.cancel_mesh_jobs();
        self.key_ctx = None;
        self.eval_key = 0;
        self.eval_outcome = None;
        self.eval_immediate = true;
        self.eval_bounds_key = 0;
        self.last_mesh_key.clear();
        self.last_mesh = None;
        self.last_quality = None;
        self.last_report = None;
        self.mesh_failed = None;
        self.resolved_key = 0;
        self.resolved_ifaces.clear();
        self.resolved_err = None;
        self.mesh_render_cache = None;
        self.mesh_with_model_cache = None;
        self.mesh_2d_cache = None;
        self.outlines_2d_key = (0, 0);
        self.gizmo_cache = None;
    }

    /// Applies watch-mode reload events to the editor caches, top-bar toast badge, and status line.
    pub fn apply_watch_events(&mut self, events: &[WatchReloadEvent]) {
        if events.is_empty() {
            return;
        }
        self.invalidate_for_watch_reload();
        let msg = if events.len() == 1 {
            events[0].summary()
        } else {
            format!("{} (+{} more)", events[0].summary(), events.len() - 1)
        };
        let any_err = events.iter().any(|e| e.error.is_some());
        self.watch_toast = Some((msg.clone(), any_err, Instant::now()));
        self.set_status(msg);
    }

    pub fn reset_for_asset_switch(&mut self) {
        self.cancel_eval_jobs();
        self.cancel_mesh_jobs();
        self.selected_feature = Some(0);
        self.selected_iface = None;
        self.pick_mode = GeomPickMode::None;
        self.node_edit = false;
        self.last_brush_pt = None;
        self.brush_dirty = false;
        self.brush_radius_custom = false;
        self.fit_requested = true;
        self.eval_immediate = true;
        self.eval_key = 0;
        self.eval_outcome = None;
        self.last_good_eval = None;
        self.eval_bounds_key = 0;
        self.eval_bounds = None;
        self.key_ctx = None;
        self.last_mesh_key.clear();
        self.last_mesh = None;
        self.last_quality = None;
        self.last_report = None;
        self.mesh_failed = None;
        self.resolved_key = 0;
        self.resolved_ifaces.clear();
        self.resolved_err = None;
        self.mesh_render_cache = None;
        self.mesh_with_model_cache = None;
        self.mesh_2d_cache = None;
        self.outlines_2d_key = (0, 0);
        self.outlines_2d.clear();
        self.gizmo_cache = None;
    }

    pub fn reconcile_selection(&mut self, project: &Project) {
        if let Some(id) = self.selected_asset
            && project.geometry(id).is_none()
        {
            self.selected_asset = None;
            self.reset_for_asset_switch();
        }
        if self.selected_asset.is_none()
            && let Some(first) = project.geometries.first()
        {
            self.selected_asset = Some(first.id);
            self.reset_for_asset_switch();
        }
    }
}

/// Polls watched external geometry files on `d` even when the detached Geometry Editor is closed
/// or unfocused. Returns `true` if any geometry asset reloaded from disk.
#[allow(dead_code)]
pub fn poll_background_watch(ctx: &egui::Context, d: &mut Doc) -> bool {
    if !d.geom_editor.watch.enabled {
        return false;
    }
    ctx.request_repaint_after(Duration::from_millis(600));
    let events = poll_watched_geometries(&mut d.project, &mut d.geom_editor.watch);
    if events.is_empty() {
        return false;
    }
    d.geom_editor.apply_watch_events(&events);
    for ev in &events {
        d.messages.push((ev.error.is_some(), ev.summary()));
    }
    sync_geometries(&mut d.project);
    prune_dangling_geom_connections(&mut d.project);
    d.touch();
    true
}

/// Shows the detached Geometry Editor window (respecting `OMP_EMBED_WINDOWS=1`).
pub fn geom_editor_window(ctx: &egui::Context, d: &mut Doc, open: &mut bool) {
    if !*open {
        d.geom_editor.cancel_jobs();
        d.geom_editor.interacting = false;
        // the part being edited goes back to its project asset when the editor closes
        if super::solidcraft_ui::persist_cad_part(d, true) {
            d.touch();
            d.commit();
        }
        return;
    }
    d.geom_editor.reconcile_selection(&d.project);
    let title = format!("Geometry Editor — {}", d.title());
    let mut select_comp_id: Option<u32> = None;
    let mut discrete_commit = false;
    let mut changed = false;

    detach::native_window_custom_titlebar(ctx, "geom_editor", &title, [1240.0, 760.0], open, |ui| {
        // Handle Undo / Redo and Escape inside the detached viewport's own input context
        // (the CAD stage has its own undo history: the CAD editor handles Ctrl+Z / Ctrl+Y itself)
        // ...and the project's own undo / redo take over when the CAD editor has nothing left to undo / redo
        if d.geom_editor.stage == GeomEditorStage::SketchCad && !ui.ctx().egui_wants_keyboard_input() {
            use egui::{Key, KeyboardShortcut as K, Modifiers as M};
            let (can_u, can_r) = (d.geom_editor.solidcraft.host.can_undo(), d.geom_editor.solidcraft.host.can_redo());
            let (redo, undo) = ui.input_mut(|i| {
                let redo = !can_r && (i.consume_shortcut(&K::new(M::COMMAND | M::SHIFT, Key::Z)) || i.consume_shortcut(&K::new(M::COMMAND, Key::Y)));
                let undo = !can_u && i.consume_shortcut(&K::new(M::COMMAND, Key::Z));
                (redo, undo)
            });
            if redo || undo {
                if super::solidcraft_ui::persist_cad_part(d, true) {
                    d.touch();
                    d.commit();
                }
                if redo {
                    d.redo();
                } else {
                    d.undo();
                }
            }
        }
        if d.geom_editor.stage != GeomEditorStage::SketchCad && !ui.ctx().egui_wants_keyboard_input() {
            use egui::{Key, KeyboardShortcut as K, Modifiers as M};
            let (r1, r2, u, esc) = ui.input_mut(|i| {
                (
                    i.consume_shortcut(&K::new(M::COMMAND | M::SHIFT, Key::Z)),
                    i.consume_shortcut(&K::new(M::COMMAND, Key::Y)),
                    i.consume_shortcut(&K::new(M::COMMAND, Key::Z)),
                    i.consume_key(M::NONE, Key::Escape),
                )
            });
            if r1 || r2 {
                d.redo();
            } else if u {
                d.undo();
            }
            if esc {
                if d.geom_editor.pick_mode != GeomPickMode::None {
                    d.geom_editor.pick_mode = GeomPickMode::None;
                }
                if d.geom_editor.node_edit {
                    d.geom_editor.node_edit = false;
                    d.geom_editor.last_brush_pt = None;
                }
            }
        }

        let out = editor_contents(ui, d);
        changed = out.changed;
        discrete_commit = out.discrete_commit;
        select_comp_id = out.select_comp;
        // the CAD part's document follows its project asset (debounced while the pointer is down)
        if super::solidcraft_ui::persist_cad_part(d, false) {
            changed = true;
            discrete_commit = true;
        }
        if d.geom_editor.solidcraft.has_pending_persist() {
            // retry when the pointer is released
            ui.ctx().request_repaint_after(Duration::from_millis(120));
        }

        let ptr_down = ui.input(|i| i.pointer.any_down());
        let typing = ui.ctx().egui_wants_keyboard_input()
            && (out.changed || d.edit_at.elapsed() < Duration::from_millis(900));
        d.geom_editor.interacting = ptr_down || typing;
    });

    if !*open {
        d.geom_editor.cancel_jobs();
        d.geom_editor.interacting = false;
    }

    if changed {
        sync_geometries(&mut d.project);
        prune_dangling_geom_connections(&mut d.project);
        d.touch();
        if discrete_commit {
            d.commit();
        }
    }
    if let Some(cid) = select_comp_id {
        d.canvas.selected = Some(Selection::Comp(cid));
        d.view = View::Map;
    }
}

enum PendingRename {
    Interface { old: String, new: String },
    Region { old: String, new: String },
    Feature { old: String, new: String },
}

enum InspectorAction {
    PromoteInlineProfile { feat_id: u32, features: Vec<GeomFeature> },
    ReloadImport { feat_id: u32, path: PathBuf, embed: bool },
}

pub(crate) struct EditorOut {
    pub(crate) changed: bool,
    pub(crate) discrete_commit: bool,
    pub(crate) select_comp: Option<u32>,
    renames: Vec<PendingRename>,
}

const GEOM_BAR_H: f32 = 38.0;
const MAC: bool = cfg!(target_os = "macos");
const MAC_PAD: f32 = 76.0;

fn titlebar_icon_button(
    ui: &mut egui::Ui,
    size: Vec2,
    enabled: bool,
    selected: bool,
    tip: &str,
    icon: Icon,
) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(size, if enabled { Sense::click() } else { Sense::hover() });
    let v = ui.visuals();
    let col = if !enabled {
        v.weak_text_color().gamma_multiply(0.6)
    } else if resp.hovered() || selected {
        v.strong_text_color()
    } else {
        v.text_color()
    };
    if enabled && (resp.hovered() || selected) {
        let bg = Rect::from_center_size(rect.center(), vec2(size.x.min(30.0), 26.0));
        let f = if resp.is_pointer_button_down_on() {
            v.widgets.active.bg_fill
        } else {
            v.widgets.hovered.bg_fill
        };
        ui.painter().rect_filled(bg, 5.0, f.gamma_multiply(if selected && !resp.hovered() { 0.6 } else { 0.9 }));
    }
    icons::paint(ui.painter(), Rect::from_center_size(rect.center(), Vec2::splat(18.0)), icon, col);
    if enabled {
        resp.on_hover_cursor(egui::CursorIcon::PointingHand).on_hover_text(tip)
    } else {
        resp.on_hover_text(tip)
    }
}

fn titlebar_window_button(ui: &mut egui::Ui, danger: bool, tip: &str, icon: Icon) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(vec2(46.0, GEOM_BAR_H), Sense::click());
    let hov = resp.hovered();
    if hov {
        let bg = if danger { Color32::from_rgb(200, 50, 50) } else { ui.visuals().widgets.hovered.bg_fill };
        ui.painter().rect_filled(rect, 0.0, bg);
    }
    let col = if hov && danger { Color32::WHITE } else { ui.visuals().text_color() };
    icons::paint(ui.painter(), Rect::from_center_size(rect.center(), Vec2::splat(20.0)), icon, col);
    resp.on_hover_text(tip)
}

fn titlebar_vsep(ui: &mut egui::Ui) {
    ui.add_space(4.0);
    let (r, _) = ui.allocate_exact_size(vec2(1.0, 18.0), Sense::hover());
    ui.painter().rect_filled(r, 0.0, ui.visuals().widgets.noninteractive.bg_stroke.color);
    ui.add_space(4.0);
}

fn resolve_material_tint(materials: &[omp::materials::MaterialDef], mat_id: &str) -> Color32 {
    let app = omp::materials::resolve_appearance(materials, mat_id);
    let alpha = ((app.opacity.clamp(0.05, 1.0) * 255.0).round() as u8).min(app.color[3].max(13));
    Color32::from_rgba_unmultiplied(app.color[0], app.color[1], app.color[2], alpha)
}

fn asset_material_color(project: &Project, asset: &GeometryAsset) -> Option<Color32> {
    for r in &asset.regions {
        if omp::materials::find_material(&project.materials, &r.name).is_some() {
            return Some(resolve_material_tint(&project.materials, &r.name));
        }
    }
    for asm in &project.assemblies {
        if asm.name == asset.name
            && let Some(mat_id) = asm
                .instances
                .iter()
                .find_map(|i| i.material_override.as_deref())
                .or_else(|| asm.parts.iter().find_map(|p| p.material_id.as_deref()))
        {
            return Some(resolve_material_tint(&project.materials, mat_id));
        }
    }
    None
}

fn draw_geom_editor_titlebar(ui: &mut egui::Ui, d: &mut Doc, out: &mut EditorOut) {
    let ctx = ui.ctx().clone();
    let dark = ui.visuals().dark_mode;
    let fill = theme::bar_fill(dark);
    let native_chrome = detach::is_native_custom_titlebar(&ctx);

    egui::Panel::top("geom_editor_titlebar")
        .exact_size(GEOM_BAR_H)
        .frame(egui::Frame::new().fill(fill))
        .show_separator_line(false)
        .show(ui, |ui| {
            let bar = ui.max_rect();

            // Drag the window by empty bar space; double-click toggles maximize.
            // Registered first so widgets added after take precedence.
            if native_chrome {
                let drag = ui.interact(bar, egui::Id::unique("geom_titlebar_drag"), Sense::click_and_drag());
                if drag.drag_started_by(egui::PointerButton::Primary) {
                    ctx.send_viewport_cmd(ViewportCommand::StartDrag);
                }
                if drag.double_clicked() {
                    let max = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
                    ctx.send_viewport_cmd(ViewportCommand::Maximized(!max));
                }
            }

            // ---- Right side (right-to-left)
            let mut right = ui.new_child(UiBuilder::new().max_rect(bar).layout(Layout::right_to_left(Align::Center)));
            right.spacing_mut().item_spacing.x = 4.0;
            if native_chrome && !MAC {
                let maximized = ctx.input(|i| i.viewport().maximized.unwrap_or(false));
                if titlebar_window_button(&mut right, true, "Close", ic::CLOSE).clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::Close);
                }
                if titlebar_window_button(
                    &mut right,
                    false,
                    if maximized { "Restore" } else { "Maximize" },
                    if maximized { ic::WIN_RESTORE } else { ic::WIN_MAX },
                )
                .clicked()
                {
                    ctx.send_viewport_cmd(ViewportCommand::Maximized(!maximized));
                }
                if titlebar_window_button(&mut right, false, "Minimize", ic::WIN_MIN).clicked() {
                    ctx.send_viewport_cmd(ViewportCommand::Minimized(true));
                }
                right.add_space(6.0);
            } else {
                right.add_space(8.0);
            }

            if d.geom_editor.stage == GeomEditorStage::SketchCad {
                let accent_bg = theme::solid_accent_bg(dark);
                let accent_fg = theme::on_solid(accent_bg);
                if right
                    .add(
                        egui::Button::new(
                            RichText::new("Convert to OMP Model").small().strong().color(accent_fg),
                        )
                        .fill(accent_bg),
                    )
                    .on_hover_text("Convert the active CAD part / assembly into OpenMultiPhysics model components")
                    .clicked()
                {
                    super::solidcraft_ui::trigger_convert_to_omp(d);
                }
                if right
                    .add(
                        egui::Button::new((icons::atom_sized(ic::SEARCH, 14.0), RichText::new("Commands").small()))
                            .frame_when_inactive(false),
                    )
                    .on_hover_text("Open the CAD command palette (Shift+K)")
                    .clicked()
                {
                    super::solidcraft_ui::toggle_command_palette(d);
                }
            }
            if right
                .add(
                    egui::Button::new((icons::atom_sized(ic::EXPORT, 14.0), RichText::new("Render").small()))
                        .frame_when_inactive(false),
                )
                .on_hover_text("Export high-resolution still render of the 3D scene")
                .clicked()
            {
                d.geom_editor.render_export.open();
            }

            // ---- Left side (left-to-right, responsive compact labels & overflow menu on narrow windows)
            let rx = right.min_rect().left();
            let lr = Rect::from_min_max(bar.min, pos2((rx - 8.0).max(bar.left() + 240.0), bar.max.y));
            let compact = lr.width() < 780.0;
            let mut left = ui.new_child(UiBuilder::new().max_rect(lr).layout(Layout::left_to_right(Align::Center)));
            left.set_clip_rect(lr);
            left.spacing_mut().item_spacing.x = 3.0;
            left.add_space(if native_chrome && MAC { MAC_PAD } else { 8.0 });

            // 1. Stage switcher pill group
            egui::Frame::new()
                .fill(left.visuals().extreme_bg_color)
                .corner_radius(6)
                .inner_margin(egui::Margin::same(2))
                .show(&mut left, |ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    for (st, lbl_full, lbl_short, tip) in [
                        (
                            GeomEditorStage::SketchCad,
                            "1. CAD",
                            "1. CAD",
                            "1. CAD — Embedded parametric CAD editor: 2D constraint sketcher, B-rep kernel, feature timeline, materials, case parameters and simulation prep. CAD engine based on SolidCraft (MIT OR Apache-2.0)",
                        ),
                        (
                            GeomEditorStage::AssemblyMaterials,
                            "2. Assembly & Materials",
                            "2. Assembly",
                            "2. Assembly, Joints & Materials — Multi-part assemblies, URDF/3MF/STL/OBJ import, material assignment, interference check, Mate Migration Wizard, and one-click Convert to OMP Model",
                        ),
                        (
                            GeomEditorStage::MeshingInterfaces,
                            "3. Meshing & Interfaces",
                            "3. Meshing",
                            "3. Meshing & Interfaces — Shared GeometryAsset setup, FE meshing, quality diagnostics, and persistent GeomSelector interface rules",
                        ),
                    ] {
                        let sel = d.geom_editor.stage == st;
                        let lbl = if compact { lbl_short } else { lbl_full };
                        if ui
                            .add(
                                egui::Button::selectable(sel, RichText::new(lbl).small().strong())
                                    .min_size(vec2(0.0, 22.0))
                                    .frame_when_inactive(false),
                            )
                            .on_hover_text(tip)
                            .clicked()
                        {
                            d.geom_editor.stage = st;
                        }
                    }
                });

            // 2. Stage 1 CAD Part selector (shown only in Stage 1)
            let in_cad = d.geom_editor.stage == GeomEditorStage::SketchCad;
            if in_cad {
                titlebar_vsep(&mut left);
                super::solidcraft_ui::draw_part_selector(&mut left, d, out);
            } else {
                titlebar_vsep(&mut left);
            }

            // 3. Undo / Redo icon buttons (Stage 2–3 check project undo/redo only)
            let can_undo = if in_cad {
                d.can_undo() || super::solidcraft_ui::can_cad_undo(d)
            } else {
                d.can_undo()
            };
            let can_redo = if in_cad {
                !d.redo.is_empty() || super::solidcraft_ui::can_cad_redo(d)
            } else {
                !d.redo.is_empty()
            };
            let m = if MAC { "⌘" } else { "Ctrl+" };
            if titlebar_icon_button(&mut left, vec2(28.0, GEOM_BAR_H), can_undo, false, &format!("Undo ({m}Z)"), ic::UNDO).clicked() {
                if !(in_cad && super::solidcraft_ui::trigger_cad_undo(d)) {
                    d.undo();
                }
            }
            if titlebar_icon_button(&mut left, vec2(28.0, GEOM_BAR_H), can_redo, false, &format!("Redo ({m}Y)"), ic::REDO).clicked() {
                if !(in_cad && super::solidcraft_ui::trigger_cad_redo(d)) {
                    d.redo();
                }
            }

            titlebar_vsep(&mut left);

            // 4. Model preview & Watch toggles (folded into compact menu on narrow windows)
            let count = d.geom_editor.watch.watched_count;
            let preview_on = d.geom_editor.show_model_preview;
            let watch_on = d.geom_editor.watch.enabled;
            if compact {
                left.menu_button(RichText::new("More").small(), |ui| {
                    if ui.checkbox(&mut d.geom_editor.show_model_preview, "Model preview overlay").changed()
                        && d.geom_editor.show_model_preview
                    {
                        d.ensure_preview();
                        ctx.request_repaint_after(Duration::from_millis(120));
                    }
                    let wlbl = if count > 0 { format!("Watch files ({count})") } else { "Watch external files".into() };
                    if ui.checkbox(&mut d.geom_editor.watch.enabled, wlbl).changed() && d.geom_editor.watch.enabled {
                        sync_stamps(&d.project, &mut d.geom_editor.watch);
                        ctx.request_repaint_after(Duration::from_millis(600));
                    }
                });
            } else {
                let preview_icon = if preview_on {
                    icons::atom_colored(ic::CUBE, 14.0, theme::accent(dark))
                } else {
                    icons::atom_sized(ic::CUBE, 14.0)
                };
                let preview_btn = egui::Button::selectable(
                    preview_on,
                    (preview_icon, RichText::new("Model preview").small()),
                )
                .frame_when_inactive(false);
                let preview_tip = if preview_on && d.preview.is_none() {
                    "Building full 3D model preview…"
                } else {
                    "Overlay the full 3D model preview (translucent) alongside the active geometry to inspect spatial placement"
                };
                if left.add(preview_btn).on_hover_text(preview_tip).clicked() {
                    d.geom_editor.show_model_preview = !preview_on;
                    if d.geom_editor.show_model_preview {
                        d.ensure_preview();
                        ctx.request_repaint_after(Duration::from_millis(120));
                    }
                }
                if d.geom_editor.show_model_preview && (d.preview_rx.is_some() || d.preview.is_none()) {
                    left.spinner();
                }

                titlebar_vsep(&mut left);

                let watch_lbl = if count > 0 { format!("Watch ({count})") } else { "Watch".to_string() };
                let icon_atom = if watch_on {
                    icons::atom_colored(ic::RELOAD, 14.0, theme::success(dark))
                } else {
                    icons::atom_sized(ic::RELOAD, 14.0)
                };
                let watch_btn = egui::Button::selectable(watch_on, (icon_atom, RichText::new(watch_lbl).small()))
                    .frame_when_inactive(false);
                let watch_tip = if count > 0 {
                    format!(
                        "Live sync {count} external CAD/mesh/CSV file(s) on disk while preserving persistent GeomSelector interfaces"
                    )
                } else {
                    "Watch external CAD/mesh/CSV files for on-disk edits and automatically reload while preserving persistent GeomSelector interfaces".to_string()
                };
                if left.add(watch_btn).on_hover_text(watch_tip).clicked() {
                    d.geom_editor.watch.enabled = !watch_on;
                    if d.geom_editor.watch.enabled {
                        sync_stamps(&d.project, &mut d.geom_editor.watch);
                        ctx.request_repaint_after(Duration::from_millis(600));
                    }
                }

                if d.geom_editor.watch.enabled {
                    let state_txt = if count > 0 {
                        RichText::new("Live").small().color(theme::success(dark))
                    } else {
                        RichText::new("No files").small().weak()
                    };
                    left.label(state_txt);
                }
            }

            if let Some((msg, is_err, _)) = d.geom_editor.watch_toast.clone() {
                let mut dismiss = false;
                let badge_col = if is_err { theme::error(dark) } else { theme::success(dark) };
                let badge_fill = badge_col.gamma_multiply(if dark { 0.16 } else { 0.12 });
                egui::Frame::new()
                    .fill(badge_fill)
                    .stroke(Stroke::new(1.0, badge_col.gamma_multiply(0.55)))
                    .corner_radius(4)
                    .inner_margin(egui::Margin::symmetric(6, 2))
                    .show(&mut left, |ui| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = 4.0;
                            icons::show(ui, if is_err { ic::ERROR } else { ic::CHECK }, 12.0, badge_col);
                            ui.label(RichText::new(&msg).small().color(badge_col));
                            if icons::tool_button(ui, ic::CLOSE, 10.0, "Dismiss reload notice").clicked() {
                                dismiss = true;
                            }
                        });
                    });
                if dismiss {
                    d.geom_editor.watch_toast = None;
                }
            }

            // Bottom hairline separator
            ui.painter().hline(
                bar.x_range(),
                bar.bottom() - 0.5,
                Stroke::new(1.0, ui.visuals().widgets.noninteractive.bg_stroke.color),
            );
        });
}

fn editor_contents(ui: &mut egui::Ui, d: &mut Doc) -> EditorOut {
    let mut out = EditorOut {
        changed: false,
        discrete_commit: false,
        select_comp: None,
        renames: Vec::new(),
    };

    // Auto-clear status after ~5 s
    if let Some(t) = d.geom_editor.status_at {
        let elapsed = t.elapsed();
        if elapsed >= Duration::from_secs(5) {
            d.geom_editor.clear_status();
        } else {
            ui.ctx().request_repaint_after(Duration::from_secs(5) - elapsed);
        }
    }

    // Auto-clear watch reload toast badge after ~8 s
    if let Some((_, _, t)) = d.geom_editor.watch_toast {
        let elapsed = t.elapsed();
        if elapsed >= Duration::from_secs(8) {
            d.geom_editor.watch_toast = None;
        } else {
            ui.ctx().request_repaint_after(Duration::from_secs(8) - elapsed);
        }
    }

    // Poll external geometry file watch mode when enabled
    if d.geom_editor.watch.enabled {
        ui.ctx().request_repaint_after(Duration::from_millis(600));
        let events = poll_watched_geometries(&mut d.project, &mut d.geom_editor.watch);
        if !events.is_empty() {
            d.geom_editor.apply_watch_events(&events);
            for ev in &events {
                d.messages.push((ev.error.is_some(), ev.summary()));
            }
            out.changed = true;
            out.discrete_commit = true;
        }
    } else {
        d.geom_editor.watch.watched_count = count_watched_files(&d.project);
    }

    // Poll async file import job (Browse / Reload / Import CAD)
    if poll_import_job(ui.ctx(), d) {
        if d.geom_editor.watch.enabled {
            sync_stamps(&d.project, &mut d.geom_editor.watch);
        }
        out.changed = true;
        out.discrete_commit = true;
    }

    // Confirm delete modal (using Project::geometry_usage + Project::remove_geometry)
    if show_delete_modal(ui.ctx(), &mut d.project, &mut d.geom_editor) {
        out.changed = true;
        out.discrete_commit = true;
    }

    // ---- Unified custom titlebar (always visible across all 3 stages)
    draw_geom_editor_titlebar(ui, d, &mut out);

    // Render Export dialog / background progress badge (accessible from any Geometry Editor 3D stage)
    let preview_vis = d.preview.as_ref().map(|p| p.visuals.as_slice()).unwrap_or(&[]);
    d.geom_editor.render_export.show_project_preview(ui.ctx(), &d.project, preview_vis, &d.geom_editor.view3d);

    // Ensure full 3D model preview is built and ghost appearances are synced across all 3 stages
    if d.geom_editor.show_model_preview {
        d.ensure_preview();
        if d.preview_rx.is_some() || (d.preview.is_none() && d.changed_at.is_some()) {
            ui.ctx().request_repaint_after(Duration::from_millis(120));
        }
    }
    sync_model_preview_ghost(&mut d.geom_editor, d.preview.as_ref(), d.preview_rev);

    match d.geom_editor.stage {
        GeomEditorStage::SketchCad => {
            super::solidcraft_ui::show_solidcraft_cad_ui(ui, d, &mut out);
            return out;
        }
        GeomEditorStage::AssemblyMaterials => {
            stage2_assembly_materials_ui(ui, d, &mut out);
            return out;
        }
        GeomEditorStage::MeshingInterfaces => {}
    }

    let active_case = d.project.cases.cases.iter().position(|c| c.active).unwrap_or(0);
    let env = case_env(&d.project.cases, active_case);

    // ---- Left rail: project assets & Used-by pills
    egui::Panel::left("geom_assets_rail")
        .default_size(180.0)
        .min_size(150.0)
        .resizable(true)
        .show(ui, |ui| {
            let (ch, dc, sc) = left_rail(ui, &mut d.project, &mut d.geom_editor);
            out.changed |= ch;
            out.discrete_commit |= dc;
            if sc.is_some() {
                out.select_comp = sc;
            }
        });

    let ex = ExprCtx::new(&d.project.cases);

    let Some(asset_id) = d.geom_editor.selected_asset else {
        d.geom_editor.cancel_jobs();
        egui::CentralPanel::default().show(ui, |ui| {
            ui.centered_and_justified(|ui| {
                ui.label(
                    RichText::new(
                        "No Geometry Assets in this model yet.\nUse + New 1D / 2D / 3D or Import CAD/Mesh on the left.",
                    )
                    .weak(),
                );
            });
        });
        return out;
    };

    let Some(mut asset) = d.project.geometry(asset_id).cloned() else {
        d.geom_editor.cancel_jobs();
        egui::CentralPanel::default().show(ui, |_| {});
        return out;
    };
    let asset_before = asset.clone();
    let consumers = asset_consumers(&d.project, asset_id);
    let needs_mesh = consumers.iter().any(|(_, kind, _, _)| kind.starts_with("fe_"));

    // Sync selected_iface with asset.interfaces (reset pick_mode on interface switch)
    let prev_iface = d.geom_editor.selected_iface.clone();
    if let Some(ref name) = d.geom_editor.selected_iface
        && !asset.interfaces.iter().any(|i| &i.name == name)
    {
        d.geom_editor.selected_iface = None;
    }
    if d.geom_editor.selected_iface.is_none() {
        d.geom_editor.selected_iface = asset.interfaces.first().map(|i| i.name.clone());
    }
    if d.geom_editor.selected_iface != prev_iface
        && !matches!(d.geom_editor.pick_mode, GeomPickMode::PickFeatureEdges(_))
    {
        d.geom_editor.pick_mode = GeomPickMode::None;
    }
    if let Some(si) = d.geom_editor.selected_feature
        && si >= asset.features.len()
    {
        d.geom_editor.selected_feature =
            (!asset.features.is_empty()).then_some(asset.features.len() - 1);
    }

    // Compute cached keys only when (geom_rev, watch_rev, selected_asset, active_case) changed
    let cur_ctx = (
        d.geom_rev,
        d.geom_editor.watch_rev,
        d.geom_editor.selected_asset,
        active_case,
    );
    if d.geom_editor.key_ctx != Some(cur_ctx) || d.geom_editor.cached_eval_hash == 0 {
        d.geom_editor.cached_eval_hash =
            eval_cache_key(&asset, &d.project.geometries, &env, d.geom_editor.watch_rev);
        d.geom_editor.cached_mesh_key =
            mesh_job_key(&asset, &d.project.geometries, &env, d.geom_editor.watch_rev);
        d.geom_editor.key_ctx = Some(cur_ctx);
    }
    let eval_hash = d.geom_editor.cached_eval_hash;
    let mesh_key = d.geom_editor.cached_mesh_key.clone();

    // ---- Step 1 evaluation (debounced ~100 ms background worker, immediate on switch)
    let eval_res = poll_or_start_eval(
        ui.ctx(),
        &mut d.geom_editor,
        &asset,
        &d.project.geometries,
        &env,
        eval_hash,
    );

    // ---- Step 2 meshing status (cancel when leaving Step 2 without node_edit, or when disabled)
    let mesh_res = if d.geom_editor.step == GeomStep::Meshing || d.geom_editor.node_edit {
        poll_or_start_mesh(
            ui.ctx(),
            &mut d.geom_editor,
            &asset,
            &d.project.geometries,
            &env,
            &mesh_key,
        )
    } else {
        d.geom_editor.cancel_mesh_jobs();
        None
    };

    if let Some(Ok(ref mesh)) = mesh_res {
        if !d.geom_editor.brush_radius_custom {
            d.geom_editor.brush_radius = (mesh.mean_edge() * 2.5).max(1e-5);
        }
        let res_hash = resolved_cache_key(&asset, &d.geom_editor.last_mesh_key);
        if d.geom_editor.resolved_key != res_hash {
            d.geom_editor.resolved_key = res_hash;
            let prev_ref = eval_res
                .as_ref()
                .and_then(|r| r.as_ref().ok())
                .or(d.geom_editor.last_good_eval.as_ref())
                .map(|o| &o.preview);
            match resolve_interfaces(mesh, &asset, prev_ref) {
                Ok(v) => {
                    d.geom_editor.resolved_ifaces = v;
                    d.geom_editor.resolved_err = None;
                }
                Err(e) => {
                    d.geom_editor.resolved_ifaces.clear();
                    d.geom_editor.resolved_err = Some(e);
                }
            }
        }
    } else {
        d.geom_editor.resolved_ifaces.clear();
        d.geom_editor.resolved_err = None;
    }

    // ---- Inspector panel (Step 1 / Step 2)
    let consumer_names: Vec<String> = consumers.iter().map(|(_, _, n, _)| n.clone()).collect();
    let mut actions = Vec::new();
    egui::Panel::left("geom_inspector")
        .default_size(300.0)
        .min_size(250.0)
        .resizable(true)
        .show(ui, |ui| {
            let (dc, rens, acts) = inspector_panel(
                ui,
                &mut asset,
                &d.project.geometries,
                &mut d.geom_editor,
                &ex,
                &env,
                needs_mesh,
                &consumer_names,
                &eval_res,
                &mesh_res,
            );
            out.discrete_commit |= dc;
            out.renames.extend(rens);
            actions.extend(acts);
        });

    // ---- Right viewport (3D/1D View3D or 2D orthographic canvas)
    d.geom_editor.view3d.apply_project_materials(&d.project);
    let mat_tint = asset_material_color(&d.project, &asset);
    let model_preview = d.preview.as_ref();
    let preview_rev = d.preview_rev;
    egui::CentralPanel::default().show(ui, |ui| {
        let dc = viewport_panel(
            ui,
            &mut asset,
            &mut d.geom_editor,
            &env,
            &eval_res,
            &mesh_res,
            mat_tint,
            model_preview,
            preview_rev,
        );
        out.discrete_commit |= dc;
    });

    if asset != asset_before {
        if let Some(slot) = d.project.geometry_mut(asset_id) {
            *slot = asset;
        }
        out.changed = true;
    }

    // Apply inspector actions (Promote inline profile to 2D asset, Async reload)
    for act in actions {
        match act {
            InspectorAction::PromoteInlineProfile { feat_id, features } => {
                let name = d.project.unique_geometry_name(&format!(
                    "{} Profile",
                    d.project.geometry(asset_id).map(|a| a.name.as_str()).unwrap_or("2D")
                ));
                let prof_asset = GeometryAsset {
                    name,
                    dim: GeomDim::D2,
                    features,
                    mesh_spec: Some(default_mesh_spec(GeomDim::D2)),
                    ..GeometryAsset::default()
                };
                let new_aid = d.project.add_geometry(prof_asset);
                if let Some(cur) = d.project.geometry_mut(asset_id)
                    && let Some(feat) = cur.features.iter_mut().find(|f| f.id == feat_id)
                {
                    match &mut feat.shape {
                        GeomOp::Extrude2D { profile, .. } | GeomOp::Revolve2D { profile, .. } => {
                            **profile = ExtrudeTarget::Profile { asset_id: new_aid, profile: None };
                        }
                        _ => {}
                    }
                }
                d.geom_editor.set_status("Promoted inline profile to a shared 2D asset");
                out.changed = true;
                out.discrete_commit = true;
            }
            InspectorAction::ReloadImport { feat_id, path, embed } => {
                start_import_read(
                    ui.ctx(),
                    &mut d.geom_editor,
                    ImportTarget::ReloadFeature { asset_id, feat_id, path, embed },
                );
            }
        }
    }

    // Apply buffered renames BEFORE geom_editor_window runs sync_geometries + prune_dangling_geom_connections
    for ren in out.renames.drain(..) {
        match ren {
            PendingRename::Interface { old, new } => {
                rename_interface(&mut d.project, asset_id, &old, &new);
                out.changed = true;
                out.discrete_commit = true;
            }
            PendingRename::Region { old, new } => {
                rename_region(&mut d.project, asset_id, &old, &new);
                out.changed = true;
                out.discrete_commit = true;
            }
            PendingRename::Feature { old, new } => {
                rename_feature(&mut d.project, asset_id, &old, &new);
                out.changed = true;
                out.discrete_commit = true;
            }
        }
    }

    out
}

// ============================================================================
// Left rail: asset list, creation, duplication, import, delete confirm, used-by
// ============================================================================

fn add_and_select_asset(project: &mut Project, st: &mut GeomEditorState, mut asset: GeometryAsset) {
    asset.name = project.unique_geometry_name(&asset.name);
    let id = project.add_geometry(asset);
    st.selected_asset = Some(id);
    st.reset_for_asset_switch();
}

/// Imports a geometry file (CAD, mesh or points) as a new geometry asset of the model, like the
/// Import button of the geometry editor with "Embed" off. Returns false for an unsupported extension.
pub fn import_geometry_file(project: &mut Project, st: &mut GeomEditorState, path: &std::path::Path) -> bool {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    if !GEOMETRY_IMPORT_EXTS.contains(&ext.as_str()) {
        return false;
    }
    let asset = build_imported_asset(path, project, None);
    add_and_select_asset(project, st, asset);
    st.set_status(format!("Imported '{}'", path.display()));
    true
}

/// File extensions the geometry import reads (CSV points are not dropped: a CSV is more likely a table).
pub const GEOMETRY_IMPORT_EXTS: [&str; 13] = ["step", "stp", "iges", "igs", "brep", "brp", "stl", "obj", "msh", "inp", "node", "bdf", "nas"];

fn asset_consumers(p: &Project, asset_id: u32) -> Vec<(u32, String, String, bool)> {
    let mut out = Vec::new();
    for c in &p.components {
        if c.geom.as_ref().is_some_and(|g| g.asset_id == asset_id) {
            out.push((c.id, c.kind.clone(), c.name.clone(), true));
        }
    }
    for f in &p.nav {
        for c in &f.components {
            if c.geom.as_ref().is_some_and(|g| g.asset_id == asset_id) {
                out.push((c.id, c.kind.clone(), format!("{}/{}", f.def, c.name), false));
            }
        }
    }
    for s in &p.subs {
        if p.nav.iter().any(|f| f.def == s.name) {
            continue;
        }
        for c in &s.components {
            if c.geom.as_ref().is_some_and(|g| g.asset_id == asset_id) {
                out.push((c.id, c.kind.clone(), format!("{}/{}", s.name, c.name), false));
            }
        }
    }
    out.sort_by(|a, b| a.2.cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
    out
}

fn left_rail(ui: &mut egui::Ui, project: &mut Project, st: &mut GeomEditorState) -> (bool, bool, Option<u32>) {
    let mut changed = false;
    let mut discrete = false;
    let mut select_comp = None;
    let dark = ui.visuals().dark_mode;

    ui.add_space(4.0);
    ui.label(RichText::new("Geometry Assets").strong());
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if ui.small_button("+ New 1D").on_hover_text("Create a 1D curve / polyline asset").clicked() {
            let mut a = convert::line1d("Line", [0.0; 3], [1.0, 0.0, 0.0]);
            if let Some(sp) = a.mesh_spec.as_mut() {
                sp.preset = Some(MeshPreset::Medium);
            }
            add_and_select_asset(project, st, a);
            changed = true;
            discrete = true;
        }
        if ui.small_button("+ New 2D").on_hover_text("Create a 2D planar sketch / shell asset").clicked() {
            let mut a = convert::rect2d("Sketch2D", [0.0, 0.0], [1.0, 0.5], 0.0);
            if let Some(sp) = a.mesh_spec.as_mut() {
                sp.preset = Some(MeshPreset::Medium);
            }
            add_and_select_asset(project, st, a);
            changed = true;
            discrete = true;
        }
        if ui.small_button("+ New 3D").on_hover_text("Create a 3D solid CAD asset").clicked() {
            let mut a = convert::box3d("Solid3D", [0.0; 3], [0.2, 0.1, 0.1], [0.0; 3]);
            if let Some(sp) = a.mesh_spec.as_mut() {
                sp.preset = Some(MeshPreset::Medium);
            }
            add_and_select_asset(project, st, a);
            changed = true;
            discrete = true;
        }
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        if ui
            .add(icons::button(ic::IMPORT, "Import…"))
            .on_hover_text("Import STEP, IGES, BREP, STL, OBJ, Gmsh .msh, Abaqus .inp, Nastran .bdf, TetGen .node, or CSV points")
            .clicked()
            && let Some(path) = rfd::FileDialog::new()
                .add_filter(
                    "CAD / Mesh / Points",
                    &["step", "stp", "iges", "igs", "brep", "brp", "stl", "obj", "msh", "inp", "node", "ele", "bdf", "nas", "dat", "csv"],
                )
                .pick_file()
        {
            if st.embed_imports {
                start_import_read(
                    ui.ctx(),
                    st,
                    ImportTarget::NewAsset { path, embed: true },
                );
            } else {
                let asset = build_imported_asset(&path, project, None);
                add_and_select_asset(project, st, asset);
                st.set_status(format!("Imported '{}'", path.display()));
                changed = true;
                discrete = true;
                note_deck_import(project, st, &path);
            }
        }
        ui.checkbox(&mut st.embed_imports, "Embed")
            .on_hover_text("Embed imported file bytes inside the model JSON so it stays portable");
    });
    ui.checkbox(&mut st.apply_deck, "Apply constraints, loads and material from the deck")
        .on_hover_text("Nastran (.bdf, .nas, .dat) and Abaqus (.inp) volume imports: also create the fixed supports and forces of the deck and set the material of the FE part bound to the mesh");
    if let Some(sel) = st.selected_asset
        && let Some(path) = deck_path_of(project, sel)
    {
        let part = bound_part(project, sel);
        let resp = ui
            .add_enabled(part.is_some(), egui::Button::new("Apply deck to bound part").small())
            .on_hover_text(match part {
                Some(_) => "Create the supports and loads of the deck and set the part material",
                None => "Bind an FE part to this geometry first (component properties)",
            });
        if resp.clicked()
            && let Some(part) = part
        {
            match apply_deck_file(project, part, &path) {
                Ok(msg) => {
                    st.set_status(msg);
                    changed = true;
                    discrete = true;
                }
                Err(e) => st.set_status(format!("Deck not applied: {e}")),
            }
        }
    }

    if st.import_job.is_some() {
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label(RichText::new("Reading file…").small().weak());
        });
    }

    ui.separator();
    // Sorted alphabetically by name, breaking ties by id
    let mut list: Vec<(u32, String, GeomDim)> = project
        .geometries
        .iter()
        .map(|g| (g.id, g.name.clone(), g.dim))
        .collect();
    list.sort_by(|a, b| a.1.to_lowercase().cmp(&b.1.to_lowercase()).then_with(|| a.0.cmp(&b.0)));

    egui::ScrollArea::vertical().id_salt("geom_asset_list").max_height(260.0).show(ui, |ui| {
        for (id, name, dim) in &list {
            let sel = st.selected_asset == Some(*id);
            let (tag, col) = theme::dim_badge(*dim, dark);
            ui.horizontal(|ui| {
                ui.label(RichText::new(tag).monospace().small().color(col));
                let label = if name.trim().is_empty() { format!("Geometry-{id}") } else { name.clone() };
                if ui.selectable_label(sel, label).clicked() && !sel {
                    st.selected_asset = Some(*id);
                    st.reset_for_asset_switch();
                }
            });
        }
        if list.is_empty() {
            ui.label(RichText::new("No geometry assets").weak());
        }
    });

    if let Some(sel_id) = st.selected_asset {
        ui.horizontal(|ui| {
            if ui
                .add(icons::button(ic::COPY, "Duplicate"))
                .on_hover_text("Duplicate the selected geometry asset")
                .clicked()
                && let Some(mut copy) = project.geometry(sel_id).cloned()
            {
                copy.name = project.unique_geometry_name(&format!("{} Copy", copy.name));
                add_and_select_asset(project, st, copy);
                changed = true;
                discrete = true;
            }
            if ui
                .add(icons::button(ic::TRASH, "Delete"))
                .on_hover_text("Delete this geometry asset (prompts for confirmation)")
                .clicked()
            {
                let name = project
                    .geometry(sel_id)
                    .map(|g| g.name.clone())
                    .unwrap_or_else(|| format!("Geometry-{sel_id}"));
                let usage = project.geometry_usage(sel_id);
                st.pending_delete = Some(PendingDeleteModal {
                    asset_id: sel_id,
                    name,
                    usage,
                });
            }
        });

        ui.separator();
        ui.label(RichText::new("Used by:").strong().small());
        let consumers = asset_consumers(project, sel_id);
        let usage = project.geometry_usage(sel_id);
        if consumers.is_empty() && usage.profile_assets.is_empty() {
            ui.label(RichText::new("Unused — bind to a component below.").small().weak());
        } else {
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
                for (cid, kind, cname, in_active) in &consumers {
                    let btn = egui::Button::new((
                        icons::atom_sized(icons::kind(kind), 13.0),
                        RichText::new(cname).small(),
                    ));
                    let resp = ui.add_enabled(*in_active, btn).on_hover_text(if *in_active {
                        "Click to select this component on the Model Map"
                    } else {
                        "Inside another subassembly level"
                    });
                    if resp.clicked() {
                        select_comp = Some(*cid);
                    }
                }
                for (aid, aname) in &usage.profile_assets {
                    let (tag, col) = theme::dim_badge(GeomDim::D3, dark);
                    let btn = egui::Button::new((
                        RichText::new(tag).monospace().small().color(col),
                        RichText::new(aname).small(),
                    ));
                    if ui
                        .add(btn)
                        .on_hover_text("3D asset referencing this 2D profile — click to open")
                        .clicked()
                    {
                        st.selected_asset = Some(*aid);
                        st.reset_for_asset_switch();
                    }
                }
            });
        }
        // Actionable one-click "Bind to component…" menu for compatible project components
        if let Some(sel_dim) = project.geometry(sel_id).map(|g| g.dim) {
            let mut bindable: Vec<(u32, String, String, bool)> = project
                .components
                .iter()
                .filter(|c| comp_accepts_geom_dim(c, sel_dim))
                .map(|c| {
                    let already = c.geom.as_ref().is_some_and(|g| g.asset_id == sel_id);
                    (c.id, c.kind.clone(), c.name.clone(), already)
                })
                .collect();
            bindable.sort_by(|a, b| a.2.to_lowercase().cmp(&b.2.to_lowercase()).then_with(|| a.0.cmp(&b.0)));
            let mut bind_cid: Option<u32> = None;
            ui.menu_button(RichText::new("+ Bind to component…").small(), |ui| {
                if bindable.is_empty() {
                    ui.label(
                        RichText::new(format!(
                            "No compatible {} components in the current model yet.",
                            theme::dim_badge(sel_dim, dark).0
                        ))
                        .small()
                        .weak(),
                    );
                } else {
                    for (cid, kind, cname, already) in &bindable {
                        let lbl = if *already {
                            format!("{cname} ({kind}) ✓")
                        } else {
                            format!("{cname} ({kind})")
                        };
                        if ui.add_enabled(!*already, egui::Button::new(lbl)).clicked() {
                            bind_cid = Some(*cid);
                            ui.close();
                        }
                    }
                }
            });
            if let Some(cid) = bind_cid
                && let Some(c) = project.comp_mut(cid)
            {
                let cname = c.name.clone();
                c.geom = Some(omp::geom::GeomRef {
                    asset_id: sel_id,
                    region: None,
                    profile: None,
                    interfaces: Vec::new(),
                });
                sync_geometries(project);
                st.set_status(format!("Bound geometry to '{cname}'"));
                changed = true;
                discrete = true;
            }
        }
    }

    (changed, discrete, select_comp)
}

/// Returns `true` when component `comp` can bind a `GeometryAsset` of dimension `dim`.
fn comp_accepts_geom_dim(comp: &omp::model::Component, dim: GeomDim) -> bool {
    match comp.kind.as_str() {
        "fe_line" => dim == GeomDim::D1,
        "fe_shell" | "mag_domain_2d" | "mag_domain_axi" | "gas_rocket_nozzle" | "pde_field_2d" | "fvm_flow_2d" => {
            dim == GeomDim::D2
        }
        "fe_solid"
        | "conveyor"
        | "peri_solid"
        | "particle_cloud"
        | "granular"
        | "mag_domain_3d"
        | "body"
        | "floor"
        | "vehicle_terrain"
        | "cfd_rotor" => dim == GeomDim::D3,
        "ac_domain" | "ac_obstacle" | "ac_block" | "cfd_domain" | "cfd_obstacle" | "cfd_wall" | "cfd_outlet" => {
            matches!(dim, GeomDim::D2 | GeomDim::D3)
        }
        "cfd_inlet" => matches!(dim, GeomDim::D1 | GeomDim::D2),
        _ => comp.geom.is_some(),
    }
}

fn show_delete_modal(ctx: &egui::Context, project: &mut Project, st: &mut GeomEditorState) -> bool {
    let Some(pending) = st.pending_delete.take() else {
        return false;
    };
    let mut confirmed = false;
    let mut cancelled = false;
    egui::Modal::new(egui::Id::unique(("confirm_delete_geom", pending.asset_id))).show(ctx, |ui| {
        ui.set_width(420.0);
        ui.heading(format!("Delete '{}'?", pending.name));
        ui.add_space(4.0);
        let n_comp = pending.usage.components.len();
        let n_prof = pending.usage.profile_assets.len();
        let n_conn = pending.usage.connection_count;
        if n_comp == 0 && n_prof == 0 && n_conn == 0 {
            ui.label("This geometry asset is unused and will be removed.");
        } else {
            ui.label(format!(
                "Removing this asset will unbind {n_comp} component(s), affect {n_prof} referencing 3D asset(s), and remove {n_conn} connection(s)."
            ));
            if !pending.usage.components.is_empty() {
                let names: Vec<&str> = pending.usage.components.iter().take(5).map(|(_, n)| n.as_str()).collect();
                let more = if n_comp > 5 { format!(" (+{} more)", n_comp - 5) } else { String::new() };
                ui.label(RichText::new(format!("Components: {}{more}", names.join(", "))).small().weak());
            }
            if !pending.usage.profile_assets.is_empty() {
                let names: Vec<&str> = pending.usage.profile_assets.iter().take(5).map(|(_, n)| n.as_str()).collect();
                ui.label(RichText::new(format!("3D profile assets: {}", names.join(", "))).small().weak());
            }
        }
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            if ui.button(RichText::new("Delete").strong().color(theme::error(ui.visuals().dark_mode))).clicked() {
                confirmed = true;
            }
            if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                cancelled = true;
            }
        });
    });

    if confirmed {
        if let Some(report) = project.remove_geometry(pending.asset_id) {
            st.set_status(format!(
                "Deleted '{}': unbound {}, affected {} asset(s), pruned {} connection(s)",
                report.name, report.unbound_components, report.affected_assets, report.pruned_connections
            ));
        }
        st.selected_asset = project.geometries.first().map(|g| g.id);
        st.reset_for_asset_switch();
        return true;
    }
    if !cancelled {
        st.pending_delete = Some(pending);
    }
    false
}

fn start_import_read(ctx: &egui::Context, st: &mut GeomEditorState, target: ImportTarget) {
    let path = match &target {
        ImportTarget::NewAsset { path, .. } | ImportTarget::ReloadFeature { path, .. } => path.clone(),
    };
    let (tx, rx) = channel();
    let ctx_cl = ctx.clone();
    std::thread::spawn(move || {
        let res = std::fs::read(&path).map_err(|e| format!("Cannot read '{}': {e}", path.display()));
        let _ = tx.send(res);
        ctx_cl.request_repaint();
    });
    st.import_job = Some((target, rx));
}

fn poll_import_job(ctx: &egui::Context, d: &mut Doc) -> bool {
    let Some((target, rx)) = d.geom_editor.import_job.take() else {
        return false;
    };
    match rx.try_recv() {
        Ok(Ok(bytes)) => match target {
            ImportTarget::NewAsset { path, embed } => {
                let asset = build_imported_asset(&path, &d.project, embed.then_some(bytes.as_slice()));
                add_and_select_asset(&mut d.project, &mut d.geom_editor, asset);
                d.geom_editor.set_status(format!("Imported '{}'", path.display()));
                note_deck_import(&mut d.project, &mut d.geom_editor, &path);
                true
            }
            ImportTarget::ReloadFeature { asset_id, feat_id, path, embed } => {
                if let Some(asset) = d.project.geometry_mut(asset_id)
                    && let Some(src) = find_import_src_mut(&mut asset.features, feat_id)
                {
                    src.path = path.display().to_string();
                    if embed {
                        src.embed_bytes(&bytes);
                    } else {
                        src.embedded_b64 = None;
                        src.sha256 = None;
                    }
                    d.geom_editor.set_status(format!("Loaded '{}'", path.display()));
                    return true;
                }
                false
            }
        },
        Ok(Err(e)) => {
            d.geom_editor.set_status(e);
            false
        }
        Err(std::sync::mpsc::TryRecvError::Empty) => {
            d.geom_editor.import_job = Some((target, rx));
            ctx.request_repaint_after(Duration::from_millis(50));
            false
        }
        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
            d.geom_editor.set_status("File import worker stopped unexpectedly");
            false
        }
    }
}

fn find_import_src_mut(feats: &mut [GeomFeature], feat_id: u32) -> Option<&mut ImportSource> {
    for f in feats {
        if f.id == feat_id {
            return import_src_mut(&mut f.shape);
        }
        match &mut f.shape {
            GeomOp::Extrude2D { profile, .. } | GeomOp::Revolve2D { profile, .. } => {
                if let ExtrudeTarget::Inline { features } = profile.as_mut()
                    && let Some(src) = find_import_src_mut(features, feat_id)
                {
                    return Some(src);
                }
            }
            _ => {}
        }
    }
    None
}

fn import_src_mut(op: &mut GeomOp) -> Option<&mut ImportSource> {
    match op {
        GeomOp::PointsCsv { src }
        | GeomOp::ShellMeshImport { src }
        | GeomOp::SurfaceImport { src }
        | GeomOp::VolumeImport { src } => Some(src),
        _ => None,
    }
}

fn build_imported_asset(
    path: &std::path::Path,
    project: &Project,
    embedded_bytes: Option<&[u8]>,
) -> GeometryAsset {
    let path_str = path.display().to_string();
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("Import");
    let mut src = ImportSource::from_path(&path_str);
    if let Some(bytes) = embedded_bytes {
        src.embed_bytes(bytes);
    }
    let (dim, shape) = match ext.as_str() {
        "csv" => (GeomDim::D1, GeomOp::PointsCsv { src }),
        "msh" | "inp" | "node" | "ele" | "bdf" | "nas" | "dat" => (GeomDim::D3, GeomOp::VolumeImport { src }),
        _ => (GeomDim::D3, GeomOp::SurfaceImport { src }),
    };
    GeometryAsset {
        id: 1,
        name: project.unique_geometry_name(stem),
        dim,
        plane: Plane::default(),
        features: vec![GeomFeature {
            id: 1,
            name: stem.to_string(),
            enabled: true,
            op: BoolOpOrMod::Union,
            region: None,
            shape,
        }],
        next_feature_id: 2,
        ..GeometryAsset::default()
    }
}

// ============================================================================
// Inspector panel (Step 1: Setup, Step 2: Meshing & Node Overrides)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn inspector_panel(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    all_assets: &[GeometryAsset],
    st: &mut GeomEditorState,
    ex: &ExprCtx,
    env: &ParamEnv,
    needs_mesh: bool,
    consumer_names: &[String],
    eval_res: &Option<Result<Arc<EvalOutcome>, String>>,
    mesh_res: &Option<Result<Arc<Mesh>, String>>,
) -> (bool, Vec<PendingRename>, Vec<InspectorAction>) {
    let mut discrete = false;
    let mut renames = Vec::new();
    let mut actions = Vec::new();
    let dark = ui.visuals().dark_mode;

    ui.add_space(4.0);
    ui.horizontal(|ui| {
        let (tag, col) = theme::dim_badge(asset.dim, dark);
        ui.label(RichText::new(tag).monospace().strong().color(col));
        ui.add(egui::TextEdit::singleline(&mut asset.name).desired_width(f32::INFINITY));
    });
    ui.add_space(4.0);
    // Two-step segmented switcher (wraps cleanly in narrow sidebars)
    ui.horizontal_wrapped(|ui| {
        if ui
            .selectable_label(
                st.step == GeomStep::Setup,
                RichText::new("1. Setup & Interfaces").strong(),
            )
            .clicked()
        {
            st.step = GeomStep::Setup;
            st.node_edit = false;
            st.last_brush_pt = None;
        }
        let step2_lbl = if needs_mesh {
            "2. Meshing (required)"
        } else {
            "2. Meshing (optional)"
        };
        if ui
            .selectable_label(st.step == GeomStep::Meshing, RichText::new(step2_lbl).strong())
            .clicked()
        {
            st.step = GeomStep::Meshing;
            st.pick_mode = GeomPickMode::None;
        }
    });
    ui.separator();

    egui::ScrollArea::vertical()
        .id_salt("geom_inspector_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| match st.step {
            GeomStep::Setup => {
                let (dc, rens, acts) = step1_setup(ui, asset, all_assets, st, ex, consumer_names, eval_res);
                discrete |= dc;
                renames.extend(rens);
                actions.extend(acts);
            }
            GeomStep::Meshing => {
                discrete |= step2_meshing(ui, asset, all_assets, st, env, needs_mesh, eval_res, mesh_res);
            }
        });

    if !st.status.is_empty() {
        ui.separator();
        ui.horizontal(|ui| {
            ui.label(RichText::new(&st.status).small().color(theme::info(dark)));
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if icons::tool_button(ui, ic::CLOSE, 11.0, "Dismiss message").clicked() {
                    st.clear_status();
                }
            });
        });
    }

    (discrete, renames, actions)
}

/// Text field buffered in `ui.data_mut` that commits on Enter / `lost_focus()` with a non-empty trimmed name.
fn buffered_rename_edit(
    ui: &mut egui::Ui,
    id_salt: impl Hash + std::fmt::Debug,
    current: &str,
    width: f32,
) -> Option<String> {
    let id = ui.make_persistent_id(id_salt);
    let mut buf = ui
        .data_mut(|d| d.get_temp::<String>(id))
        .unwrap_or_else(|| current.to_string());
    let mut te = egui::TextEdit::singleline(&mut buf);
    if width.is_finite() {
        te = te.desired_width(width);
    } else {
        te = te.desired_width(f32::INFINITY);
    }
    let r = ui.add(te);
    let committed = r.lost_focus() || (r.has_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)));
    if committed {
        let trimmed = buf.trim().to_string();
        ui.data_mut(|d| d.remove::<String>(id));
        if !trimmed.is_empty() && trimmed != current {
            return Some(trimmed);
        }
        return None;
    }
    if r.has_focus() || r.changed() {
        ui.data_mut(|d| d.insert_temp(id, buf));
    } else {
        ui.data_mut(|d| d.insert_temp(id, current.to_string()));
    }
    None
}

fn migrate_collapse_id(ctx: &egui::Context, old_id: egui::Id, new_id: egui::Id) {
    let old_cs = egui::collapsing_header::CollapsingState::load_with_default_open(ctx, old_id, false);
    let mut new_cs = egui::collapsing_header::CollapsingState::load_with_default_open(ctx, new_id, false);
    new_cs.set_open(old_cs.is_open());
    new_cs.store(ctx);
}

fn step1_setup(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    all_assets: &[GeometryAsset],
    st: &mut GeomEditorState,
    ex: &ExprCtx,
    consumer_names: &[String],
    eval_res: &Option<Result<Arc<EvalOutcome>, String>>,
) -> (bool, Vec<PendingRename>, Vec<InspectorAction>) {
    let mut discrete = false;
    let mut renames = Vec::new();
    let mut actions = Vec::new();

    step1_eval_summary(ui, asset, st, eval_res);

    // 2D plane transform
    if asset.dim == GeomDim::D2 {
        egui::CollapsingHeader::new(RichText::new("Sketch Plane (3D placement)").strong())
            .id_salt(("geom_plane", asset.id))
            .default_open(false)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("origin [m]").small());
                    for val in &mut asset.plane.origin {
                        num_edit(ui, val);
                    }
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("rot [deg]").small());
                    for val in &mut asset.plane.rot {
                        num_edit(ui, val);
                    }
                });
            });
    }

    let (dc_f, rens_f, acts_f) = step1_feature_tree(ui, asset, all_assets, st, ex);
    discrete |= dc_f;
    renames.extend(rens_f);
    actions.extend(acts_f);

    let (dc_r, rens_r) = step1_regions_section(ui, asset);
    discrete |= dc_r;
    renames.extend(rens_r);

    let (dc_i, rens_i) = step1_interfaces_section(ui, asset, st, consumer_names);
    discrete |= dc_i;
    renames.extend(rens_i);

    (discrete, renames, actions)
}

fn step1_eval_summary(
    ui: &mut egui::Ui,
    asset: &GeometryAsset,
    st: &GeomEditorState,
    eval_res: &Option<Result<Arc<EvalOutcome>, String>>,
) {
    let dark = ui.visuals().dark_mode;
    if st.eval_job.is_some() || st.eval_want.is_some() {
        ui.horizontal(|ui| {
            ui.spinner();
            ui.label(RichText::new("Evaluating…").small().weak());
        });
    }
    match eval_res {
        Some(Ok(out)) => {
            for w in &out.warnings {
                ui.horizontal_wrapped(|ui| {
                    icons::show(ui, ic::WARNING, 13.0, theme::warn(dark));
                    ui.label(RichText::new(w).small().color(theme::warn(dark)));
                });
            }
            let p = &out.preview.props;
            if asset.dim == GeomDim::D3 && p.volume > 0.0 {
                ui.label(
                    RichText::new(format!(
                        "V = {} m³ · A = {} m²{}",
                        omp::model::fmt_num(p.volume),
                        omp::model::fmt_num(p.area),
                        if out.used_occt { " · OCCT" } else { "" }
                    ))
                    .small()
                    .weak(),
                );
            } else if asset.dim == GeomDim::D2 && p.area > 0.0 {
                ui.label(
                    RichText::new(format!("Area = {} m²", omp::model::fmt_num(p.area)))
                        .small()
                        .weak(),
                );
            }
        }
        Some(Err(e)) => {
            ui.colored_label(theme::error(dark), format!("Geometry error: {e}"));
        }
        None => {}
    }
}

fn step1_feature_tree(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    all_assets: &[GeometryAsset],
    st: &mut GeomEditorState,
    ex: &ExprCtx,
) -> (bool, Vec<PendingRename>, Vec<InspectorAction>) {
    let mut discrete = false;
    let mut renames = Vec::new();
    let mut actions = Vec::new();
    let asset_id = asset.id;
    let asset_dim = asset.dim;

    egui::CollapsingHeader::new(RichText::new(format!("Features ({})", asset.features.len())).strong())
        .id_salt(("geom_feats", asset_id))
        .default_open(true)
        .show(ui, |ui| {
            let mut mv: Option<(usize, isize)> = None;
            let mut del: Option<usize> = None;
            let mut dup: Option<usize> = None;
            let reg_names: Vec<String> = asset.regions.iter().map(|r| r.name.clone()).collect();
            let feat_choices: Vec<(u32, String)> = asset
                .features
                .iter()
                .map(|f| {
                    let lbl = if f.name.trim().is_empty() {
                        geom_op_name(&f.shape).to_string()
                    } else {
                        f.name.clone()
                    };
                    (f.id, lbl)
                })
                .collect();
            let n_feats = asset.features.len();

            for (i, feat) in asset.features.iter_mut().enumerate() {
                let sel = st.selected_feature == Some(i);
                let item_id = ui.make_persistent_id(("geom_feat_item", asset_id, feat.id));
                let cstate = egui::collapsing_header::CollapsingState::load_with_default_open(
                    ui.ctx(),
                    item_id,
                    false,
                );
                let was_open = cstate.is_open();
                let display_name = if feat.name.trim().is_empty() {
                    geom_op_name(&feat.shape)
                } else {
                    feat.name.as_str()
                };
                let mut name_text = RichText::new(display_name);
                if !feat.enabled {
                    name_text = name_text.weak().strikethrough();
                }
                let mut name_clicked = false;
                cstate
                    .show_header(ui, |ui| {
                        ui.label(RichText::new(format!("#{}", feat.id)).monospace().small().weak());
                        if ui.selectable_label(sel, name_text).clicked() {
                            st.selected_feature = Some(i);
                            name_clicked = true;
                        }
                    })
                    .body(|ui| {
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                if ui.checkbox(&mut feat.enabled, "Enabled").changed() {
                                    discrete = true;
                                }
                                ui.label(RichText::new(geom_op_name(&feat.shape)).small().weak());
                                if i > 0
                                    && icons::tool_button(ui, ic::ARROW_UP, 13.0, "Move feature up").clicked()
                                {
                                    mv = Some((i, -1));
                                }
                                if i + 1 < n_feats
                                    && icons::tool_button(ui, ic::CHEVRON_DOWN, 13.0, "Move feature down").clicked()
                                {
                                    mv = Some((i, 1));
                                }
                                if icons::tool_button(ui, ic::COPY, 13.0, "Duplicate feature").clicked() {
                                    dup = Some(i);
                                }
                                if icons::tool_button(ui, ic::TRASH, 13.0, "Delete feature").clicked() {
                                    del = Some(i);
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label("Name");
                                if let Some(new) = buffered_rename_edit(
                                    ui,
                                    ("feat_rename", asset_id, feat.id),
                                    &feat.name,
                                    150.0,
                                ) {
                                    renames.push(PendingRename::Feature {
                                        old: feat.name.clone(),
                                        new,
                                    });
                                    discrete = true;
                                }
                            });
                            if !is_modifier(&feat.shape) && asset_dim != GeomDim::D1 {
                                ui.horizontal_wrapped(|ui| {
                                    ui.label("Op");
                                    egui::ComboBox::from_id_salt(("feat_op", feat.id))
                                        .selected_text(feat.op.name())
                                        .width(105.0)
                                        .show_ui(ui, |ui| {
                                            for op in [
                                                BoolOpOrMod::Union,
                                                BoolOpOrMod::Subtract,
                                                BoolOpOrMod::Intersect,
                                                BoolOpOrMod::Partition,
                                            ] {
                                                if ui.selectable_value(&mut feat.op, op, op.name()).changed() {
                                                    discrete = true;
                                                }
                                            }
                                        });
                                    if !reg_names.is_empty() {
                                        ui.label("Region");
                                        let cur_r = feat.region.clone().unwrap_or_else(|| "(default)".into());
                                        egui::ComboBox::from_id_salt(("feat_reg", feat.id))
                                            .selected_text(cur_r)
                                            .width(95.0)
                                            .show_ui(ui, |ui| {
                                                if ui.selectable_label(feat.region.is_none(), "(default)").clicked() {
                                                    feat.region = None;
                                                    discrete = true;
                                                }
                                                for rn in &reg_names {
                                                    if ui
                                                        .selectable_label(
                                                            feat.region.as_deref() == Some(rn.as_str()),
                                                            rn,
                                                        )
                                                        .clicked()
                                                    {
                                                        feat.region = Some(rn.clone());
                                                        discrete = true;
                                                    }
                                                }
                                            });
                                    }
                                });
                            } else if !reg_names.is_empty() && !is_modifier(&feat.shape) {
                                ui.horizontal(|ui| {
                                    ui.label("Region");
                                    let cur_r = feat.region.clone().unwrap_or_else(|| "(default)".into());
                                    egui::ComboBox::from_id_salt(("feat_reg1", feat.id))
                                        .selected_text(cur_r)
                                        .show_ui(ui, |ui| {
                                            if ui.selectable_label(feat.region.is_none(), "(default)").clicked() {
                                                feat.region = None;
                                                discrete = true;
                                            }
                                            for rn in &reg_names {
                                                if ui
                                                    .selectable_label(
                                                        feat.region.as_deref() == Some(rn.as_str()),
                                                        rn,
                                                    )
                                                    .clicked()
                                                {
                                                    feat.region = Some(rn.clone());
                                                    discrete = true;
                                                }
                                            }
                                        });
                                });
                            }
                            let fid = feat.id;
                            let (dc, acts) = geom_op_editor(
                                ui,
                                &mut feat.shape,
                                fid,
                                all_assets,
                                asset_id,
                                &feat_choices,
                                st,
                                ex,
                            );
                            discrete |= dc;
                            actions.extend(acts);
                        });
                    });
                if name_clicked {
                    let mut cs = egui::collapsing_header::CollapsingState::load_with_default_open(
                        ui.ctx(),
                        item_id,
                        false,
                    );
                    cs.toggle(ui);
                    cs.store(ui.ctx());
                } else {
                    let cs = egui::collapsing_header::CollapsingState::load_with_default_open(
                        ui.ctx(),
                        item_id,
                        false,
                    );
                    if !was_open && cs.is_open() {
                        st.selected_feature = Some(i);
                    }
                }
            }
            if asset.features.is_empty() {
                ui.label(RichText::new("No features yet. Add a primitive or import below.").weak());
            }

            ui.horizontal_wrapped(|ui| {
                ui.menu_button("+ Add feature", |ui| {
                    for (label, shape, op) in feature_templates(asset_dim) {
                        if ui.button(label).clicked() {
                            let nid = asset.alloc_feature_id();
                            let name = format!("{label}{nid}");
                            asset.features.push(GeomFeature {
                                id: nid,
                                name,
                                enabled: true,
                                op,
                                region: None,
                                shape,
                            });
                            let new_id = ui.make_persistent_id(("geom_feat_item", asset_id, nid));
                            let mut cs = egui::collapsing_header::CollapsingState::load_with_default_open(
                                ui.ctx(),
                                new_id,
                                true,
                            );
                            cs.set_open(true);
                            cs.store(ui.ctx());
                            st.selected_feature = Some(asset.features.len() - 1);
                            discrete = true;
                            ui.close();
                        }
                    }
                });
            });

            if let Some((i, d)) = mv {
                let j = (i as isize + d) as usize;
                asset.features.swap(i, j);
                st.selected_feature = Some(j);
                discrete = true;
            }
            if let Some(i) = dup {
                let mut copy = asset.features[i].clone();
                let nid = asset.alloc_feature_id();
                copy.id = nid;
                copy.name = format!("{} copy", copy.name);
                asset.features.insert(i + 1, copy);
                let new_id = ui.make_persistent_id(("geom_feat_item", asset_id, nid));
                let mut cs = egui::collapsing_header::CollapsingState::load_with_default_open(
                    ui.ctx(),
                    new_id,
                    true,
                );
                cs.set_open(true);
                cs.store(ui.ctx());
                st.selected_feature = Some(i + 1);
                discrete = true;
            }
            if let Some(i) = del {
                let removed_id = asset.features[i].id;
                asset.features.remove(i);
                if st.pick_mode == GeomPickMode::PickFeatureEdges(removed_id) {
                    st.pick_mode = GeomPickMode::None;
                }
                st.selected_feature = (!asset.features.is_empty()).then(|| i.min(asset.features.len() - 1));
                discrete = true;
            }
        });

    (discrete, renames, actions)
}

fn step1_regions_section(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
) -> (bool, Vec<PendingRename>) {
    let mut discrete = false;
    let mut renames = Vec::new();
    let asset_id = asset.id;

    egui::CollapsingHeader::new(RichText::new(format!("Regions ({})", asset.regions.len())).strong())
        .id_salt(("geom_regs", asset_id))
        .default_open(!asset.regions.is_empty())
        .show(ui, |ui| {
            ui.label(
                RichText::new("Named sub-regions for multi-material FEA or fluid/solid partitions.")
                    .small()
                    .weak(),
            );
            let mut rm_reg = None;
            let mut seen_names: HashMap<String, usize> = HashMap::new();
            for (ri, reg) in asset.regions.iter_mut().enumerate() {
                let occ = *seen_names.entry(reg.name.clone()).and_modify(|c| *c += 1).or_insert(0);
                let item_id = ui.make_persistent_id(("geom_reg_item", asset_id, reg.name.as_str(), occ));
                let cstate = egui::collapsing_header::CollapsingState::load_with_default_open(
                    ui.ctx(),
                    item_id,
                    false,
                );
                let display_name = if reg.name.trim().is_empty() {
                    "(unnamed region)"
                } else {
                    reg.name.as_str()
                };
                let mut name_clicked = false;
                cstate
                    .show_header(ui, |ui| {
                        if ui.selectable_label(false, display_name).clicked() {
                            name_clicked = true;
                        }
                    })
                    .body(|ui| {
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                let mut col = reg.color.unwrap_or([130, 170, 220]);
                                if ui.color_edit_button_srgb(&mut col).changed() {
                                    reg.color = Some(col);
                                }
                                ui.label("Name");
                                if let Some(new) = buffered_rename_edit(
                                    ui,
                                    ("reg_rename", asset_id, reg.name.as_str(), occ),
                                    &reg.name,
                                    120.0,
                                ) {
                                    let new_id = ui.make_persistent_id(("geom_reg_item", asset_id, new.as_str(), 0usize));
                                    migrate_collapse_id(ui.ctx(), item_id, new_id);
                                    renames.push(PendingRename::Region {
                                        old: reg.name.clone(),
                                        new,
                                    });
                                    discrete = true;
                                }
                                if icons::tool_button(ui, ic::TRASH, 13.0, "Delete region").clicked() {
                                    rm_reg = Some(ri);
                                }
                            });
                            ui.horizontal(|ui| {
                                ui.label("Note");
                                ui.add(
                                    egui::TextEdit::singleline(&mut reg.note)
                                        .hint_text("optional note")
                                        .desired_width(f32::INFINITY),
                                );
                            });
                        });
                    });
                if name_clicked {
                    let mut cs = egui::collapsing_header::CollapsingState::load_with_default_open(
                        ui.ctx(),
                        item_id,
                        false,
                    );
                    cs.toggle(ui);
                    cs.store(ui.ctx());
                }
            }
            if let Some(ri) = rm_reg {
                asset.regions.remove(ri);
                discrete = true;
            }
            if ui.small_button("+ Add region").clicked() {
                let mut n = asset.regions.len() + 1;
                while asset.regions.iter().any(|r| r.name == format!("region_{n}")) {
                    n += 1;
                }
                let name = format!("region_{n}");
                let palette = [[110, 175, 240], [235, 145, 85], [110, 210, 140], [210, 130, 225]];
                asset.regions.push(RegionTag {
                    name: name.clone(),
                    color: Some(palette[(n - 1) % palette.len()]),
                    note: String::new(),
                });
                let new_id = ui.make_persistent_id(("geom_reg_item", asset_id, name.as_str(), 0usize));
                let mut cs = egui::collapsing_header::CollapsingState::load_with_default_open(
                    ui.ctx(),
                    new_id,
                    true,
                );
                cs.set_open(true);
                cs.store(ui.ctx());
                discrete = true;
            }
        });

    (discrete, renames)
}

fn step1_interfaces_section(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    st: &mut GeomEditorState,
    consumer_names: &[String],
) -> (bool, Vec<PendingRename>) {
    let mut discrete = false;
    let mut renames = Vec::new();
    let asset_id = asset.id;
    let asset_dim = asset.dim;

    egui::CollapsingHeader::new(RichText::new(format!("Interfaces ({})", asset.interfaces.len())).strong())
        .id_salt(("geom_ifaces", asset_id))
        .default_open(true)
        .show(ui, |ui| {
            let usage_note = if consumer_names.is_empty() {
                "Not bound to a component yet — use '+ Bind to component…' on the left rail to expose these interfaces as connection ports.".to_string()
            } else {
                format!(
                    "Exposed as connection ports on: {}.",
                    consumer_names.join(", ")
                )
            };
            ui.label(RichText::new(usage_note).small().weak());
            let mut rm_iface = None;
            let regions_snap = asset.regions.clone();
            let mut seen_names: HashMap<String, usize> = HashMap::new();
            for (ii, iface) in asset.interfaces.iter_mut().enumerate() {
                let occ = *seen_names.entry(iface.name.clone()).and_modify(|c| *c += 1).or_insert(0);
                let sel = st.selected_iface.as_deref() == Some(iface.name.as_str());
                let item_id = ui.make_persistent_id(("geom_iface_item", asset_id, iface.name.as_str(), occ));
                let cstate = egui::collapsing_header::CollapsingState::load_with_default_open(
                    ui.ctx(),
                    item_id,
                    false,
                );
                let was_open = cstate.is_open();
                let display_name = if iface.name.trim().is_empty() {
                    "(unnamed interface)"
                } else {
                    iface.name.as_str()
                };
                let mut name_clicked = false;
                cstate
                    .show_header(ui, |ui| {
                        if ui.selectable_label(sel, display_name).clicked() {
                            if !sel {
                                st.pick_mode = GeomPickMode::None;
                            }
                            st.selected_iface = Some(iface.name.clone());
                            name_clicked = true;
                        }
                    })
                    .body(|ui| {
                        egui::Frame::group(ui.style()).show(ui, |ui| {
                            ui.horizontal_wrapped(|ui| {
                                ui.label("Name");
                                if let Some(new) = buffered_rename_edit(
                                    ui,
                                    ("iface_rename", asset_id, iface.name.as_str(), occ),
                                    &iface.name,
                                    110.0,
                                ) {
                                    let new_id = ui.make_persistent_id(("geom_iface_item", asset_id, new.as_str(), 0usize));
                                    migrate_collapse_id(ui.ctx(), item_id, new_id);
                                    if st.selected_iface.as_deref() == Some(iface.name.as_str()) {
                                        st.selected_iface = Some(new.clone());
                                    }
                                    renames.push(PendingRename::Interface {
                                        old: iface.name.clone(),
                                        new,
                                    });
                                    discrete = true;
                                }
                                egui::ComboBox::from_id_salt(("iface_ekind", asset_id, iface.name.as_str(), occ))
                                    .selected_text(format!("{:?}", iface.entity_kind))
                                    .width(66.0)
                                    .show_ui(ui, |ui| {
                                        for k in [
                                            GeomEntityKind::Face,
                                            GeomEntityKind::Line,
                                            GeomEntityKind::Point,
                                            GeomEntityKind::Volume,
                                        ] {
                                            if ui.selectable_value(&mut iface.entity_kind, k, format!("{k:?}")).changed() {
                                                discrete = true;
                                            }
                                        }
                                    });
                                if icons::tool_button(ui, ic::TRASH, 13.0, "Delete interface").clicked() {
                                    rm_iface = Some(ii);
                                }
                            });
                            if ui.checkbox(&mut iface.surface_only, "Surface / boundary only").changed() {
                                st.resolved_key = 0;
                                discrete = true;
                            }

                            // Viewport pick buttons
                            ui.label(RichText::new("Viewport pick:").small().strong());
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
                                let modes: &[(GeomPickMode, &str)] = match asset_dim {
                                    GeomDim::D3 => &[
                                        (GeomPickMode::PickFace, "Pick Face"),
                                        (GeomPickMode::PickEdge, "Pick Edge"),
                                        (GeomPickMode::PickPoint, "Pick Point"),
                                        (GeomPickMode::TangentChain, "Tangent Chain"),
                                        (GeomPickMode::TangentEdge, "Tangent Edge"),
                                    ],
                                    GeomDim::D2 | GeomDim::D1 => &[
                                        (GeomPickMode::PickEdge, "Pick Edge"),
                                        (GeomPickMode::PickPoint, "Pick Point"),
                                    ],
                                };
                                for &(m, lbl) in modes {
                                    let on = st.selected_iface.as_deref() == Some(iface.name.as_str())
                                        && st.pick_mode == m;
                                    if ui.selectable_label(on, lbl).clicked() {
                                        st.selected_iface = Some(iface.name.clone());
                                        st.pick_mode = if on { GeomPickMode::None } else { m };
                                        st.clear_status();
                                    }
                                }
                            });
                            if st.selected_iface.as_deref() == Some(iface.name.as_str())
                                && matches!(st.pick_mode, GeomPickMode::TangentChain | GeomPickMode::TangentEdge)
                            {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("chain angle°").small());
                                    super::numfield::bounded_drag(ui, &mut st.pick_angle, (0.0) as f64, (180.0) as f64, |dv| dv.speed(0.5));
                                });
                            }

                            // Selector list
                            let mut rm_sel = None;
                            for (si, sel) in iface.selectors.iter_mut().enumerate() {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new(geom_sel_name(sel)).small().strong());
                                    if icons::tool_button(ui, ic::CLOSE, 11.0, "Remove selector rule").clicked() {
                                        rm_sel = Some(si);
                                    }
                                });
                                geom_sel_editor(ui, sel, &regions_snap);
                            }
                            if let Some(si) = rm_sel {
                                iface.selectors.remove(si);
                                st.resolved_key = 0;
                                discrete = true;
                            }
                            ui.menu_button("+ Add selector rule", |ui| {
                                let presets: Vec<(&str, GeomSelector)> = vec![
                                    ("Plane", GeomSelector::Plane { point: [0.0; 3], normal: [0.0, 0.0, 1.0], tol: 1e-4 }),
                                    ("Box", GeomSelector::Box { min: [-0.05; 3], max: [0.05; 3] }),
                                    ("Sphere", GeomSelector::Sphere { center: [0.0; 3], radius: 0.05 }),
                                    ("Nearest Point", GeomSelector::Nearest { point: [0.0; 3] }),
                                    ("All", GeomSelector::All),
                                    ("Region", GeomSelector::Region { name: regions_snap.first().map(|r| r.name.clone()).unwrap_or_else(|| "default".into()) }),
                                    ("Tangent Chain", GeomSelector::Tangent { seed: [0.0; 3], angle_deg: DEFAULT_TANGENT_ANGLE }),
                                    ("Tangent Edge", GeomSelector::TangentEdge { seed: [0.0; 3], angle_deg: DEFAULT_TANGENT_ANGLE, crease: DEFAULT_CREASE_ANGLE }),
                                    ("CAD Face", GeomSelector::CadFace { feature: 0, face: 0 }),
                                    ("CAD Edge", GeomSelector::CadEdge { feature: 0, edge: 0 }),
                                    ("CAD Vertex", GeomSelector::CadVertex { feature: 0, vertex: 0 }),
                                ];
                                for (lbl, s) in presets {
                                    if ui.button(lbl).clicked() {
                                        st.selected_iface = Some(iface.name.clone());
                                        iface.selectors.push(s);
                                        st.resolved_key = 0;
                                        discrete = true;
                                        ui.close();
                                    }
                                }
                            });
                        });
                    });
                if name_clicked {
                    let mut cs = egui::collapsing_header::CollapsingState::load_with_default_open(
                        ui.ctx(),
                        item_id,
                        false,
                    );
                    cs.toggle(ui);
                    cs.store(ui.ctx());
                } else {
                    let cs = egui::collapsing_header::CollapsingState::load_with_default_open(
                        ui.ctx(),
                        item_id,
                        false,
                    );
                    if !was_open && cs.is_open() {
                        if !sel {
                            st.pick_mode = GeomPickMode::None;
                        }
                        st.selected_iface = Some(iface.name.clone());
                    }
                }
            }
            if let Some(ii) = rm_iface {
                let removed = asset.interfaces.remove(ii).name;
                asset.node_overrides.retain(|o| o.interface_name != removed);
                st.resolved_key = 0;
                if st.selected_iface.as_deref() == Some(removed.as_str()) {
                    st.selected_iface = asset.interfaces.first().map(|i| i.name.clone());
                    st.pick_mode = GeomPickMode::None;
                    st.node_edit = false;
                }
                discrete = true;
            }
            if ui.small_button("+ Add interface").clicked() {
                let mut n = asset.interfaces.len() + 1;
                while asset.interfaces.iter().any(|i| i.name == format!("iface_{n}")) {
                    n += 1;
                }
                let name = format!("iface_{n}");
                let entity_kind = match asset_dim {
                    GeomDim::D1 => GeomEntityKind::Point,
                    GeomDim::D2 => GeomEntityKind::Line,
                    GeomDim::D3 => GeomEntityKind::Face,
                };
                asset.interfaces.push(GeomInterfaceDef {
                    name: name.clone(),
                    entity_kind,
                    selectors: Vec::new(),
                    surface_only: true,
                    frame_axis: None,
                    default_domain: None,
                });
                let new_id = ui.make_persistent_id(("geom_iface_item", asset_id, name.as_str(), 0usize));
                let mut cs = egui::collapsing_header::CollapsingState::load_with_default_open(
                    ui.ctx(),
                    new_id,
                    true,
                );
                cs.set_open(true);
                cs.store(ui.ctx());
                st.selected_iface = Some(name);
                st.pick_mode = GeomPickMode::None;
                discrete = true;
            }
        });

    (discrete, renames)
}

// ============================================================================
// Step 2: Meshing & Node Overrides
// ============================================================================

fn allowed_shapes(dim: GeomDim) -> &'static [(ElemShape, &'static str)] {
    match dim {
        GeomDim::D1 => &[
            (ElemShape::Seg2, "Seg2 (2-node line)"),
            (ElemShape::Seg3, "Seg3 (3-node quadratic line)"),
        ],
        GeomDim::D2 => &[
            (ElemShape::Tri3, "Tri3 (3-node triangle)"),
            (ElemShape::Tri6, "Tri6 (6-node quadratic triangle)"),
            (ElemShape::Quad4, "Quad4 (4-node quad)"),
            (ElemShape::Quad8, "Quad8 (8-node quadratic quad)"),
        ],
        GeomDim::D3 => &[
            (ElemShape::Tet4, "Tet4 (4-node tetrahedron)"),
            (ElemShape::Tet10, "Tet10 (10-node quadratic tet)"),
            (ElemShape::Hex8, "Hex8 (8-node hexahedron)"),
            (ElemShape::Hex20, "Hex20 (20-node quadratic hex)"),
        ],
    }
}

fn default_mesh_spec(dim: GeomDim) -> MeshSpec {
    MeshSpec {
        enabled: true,
        shape: allowed_shapes(dim)[0].0,
        preset: Some(MeshPreset::Medium),
        size: 0.05,
        min_size: 0.01,
        growth: 1.35,
        auto_refine: true,
        crease_angle: DEFAULT_CREASE_ANGLE,
        ext: Default::default(),
    }
}


// ============================================================================
// Nastran / Abaqus deck: constraints, loads and material
// ============================================================================

fn is_deck_path(path: &str) -> bool {
    let l = path.to_lowercase();
    omp::fe::deck::is_nastran(path) || l.ends_with(".inp")
}

/// Deck file of a volume-import asset (path-based imports only), if it is one.
fn deck_path_of(project: &Project, asset_id: u32) -> Option<String> {
    let a = project.geometry(asset_id)?;
    a.features.iter().find_map(|f| match &f.shape {
        GeomOp::VolumeImport { src } if is_deck_path(&src.path) && std::path::Path::new(&src.path).is_file() => Some(src.path.clone()),
        _ => None,
    })
}

/// First component of the model bound to the geometry asset (the FE part the deck is applied to).
fn bound_part(project: &Project, asset_id: u32) -> Option<u32> {
    project.components.iter().find(|c| c.geom.as_ref().is_some_and(|g| g.asset_id == asset_id)).map(|c| c.id)
}

fn apply_deck_file(project: &mut Project, part: u32, path: &str) -> Result<String, String> {
    let model = omp::fe::deck::read(path)?;
    let r = omp::fe::deck::apply_deck(project, part, &model)?;
    let mut msg = format!("Applied deck '{path}': {} support(s), {} load(s){}", r.supports, r.loads, if r.material { ", material" } else { "" });
    if let Some(w) = r.warnings.first() {
        msg.push_str(&format!(" ({} note(s), first: {w})", r.warnings.len()));
    }
    Ok(msg)
}

/// After a deck import with the checkbox on: apply it when an FE part is already bound, otherwise
/// say what to do next.
fn note_deck_import(project: &mut Project, st: &mut GeomEditorState, path: &std::path::Path) {
    let ps = path.display().to_string();
    if !st.apply_deck || !is_deck_path(&ps) {
        return;
    }
    let Some(id) = st.selected_asset else { return };
    match bound_part(project, id) {
        Some(part) => match apply_deck_file(project, part, &ps) {
            Ok(msg) => st.set_status(msg),
            Err(e) => st.set_status(format!("Deck not applied: {e}")),
        },
        None => st.set_status(format!("Imported '{ps}'. Bind an FE part to the geometry, then press 'Apply deck to bound part'.")),
    }
}

// ============================================================================
// Advanced meshing (MeshSpec::ext)
// ============================================================================

fn drag_f(ui: &mut egui::Ui, v: &mut f64, lo: f64, hi: f64, speed: f64, tip: &str) -> bool {
    super::numfield::bounded_drag(ui, v, lo, hi, |dv| dv.speed(speed).max_decimals(5)).on_hover_text(tip).changed()
}

fn drag_u(ui: &mut egui::Ui, v: &mut u32, lo: u32, hi: u32) -> bool {
    numfield::bounded_drag(ui, v, lo as f64, hi as f64, |dv| dv.speed(0.2)).changed()
}

fn v3_row(ui: &mut egui::Ui, label: &str, v: &mut [f64; 3]) -> bool {
    let mut ch = false;
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(label).small());
        for c in v.iter_mut() {
            ch |= numfield::bounded_drag(ui, c, -1e9, 1e9, |dv| dv.speed(0.01).max_decimals(5)).changed();
        }
    });
    ch
}

/// Plane selector (point + normal + tolerance) of a periodic face; other selector kinds set by MCP stay as they are.
fn plane_sel_row(ui: &mut egui::Ui, label: &str, sel: &mut Vec<omp::fe::Selector>) -> bool {
    let mut ch = false;
    if !matches!(sel.as_slice(), [omp::fe::Selector::Plane { .. }]) {
        if sel.is_empty() {
            *sel = vec![omp::fe::Selector::Plane { point: [0.0; 3], normal: [1.0, 0.0, 0.0], tol: 1e-6 }];
            ch = true;
        } else {
            ui.label(RichText::new(format!("{label}: {} selector(s) (edit via MCP)", sel.len())).small().weak());
            if ui.small_button(format!("Replace {label} by a plane")).clicked() {
                *sel = vec![omp::fe::Selector::Plane { point: [0.0; 3], normal: [1.0, 0.0, 0.0], tol: 1e-6 }];
                ch = true;
            }
            return ch;
        }
    }
    if let [omp::fe::Selector::Plane { point, normal, tol }] = sel.as_mut_slice() {
        ui.label(RichText::new(format!("{label} plane")).small().strong());
        ch |= v3_row(ui, "point [m]", point);
        ch |= v3_row(ui, "normal", normal);
        ui.horizontal(|ui| {
            ui.label(RichText::new("tol [m]").small());
            ch |= drag_f(ui, tol, 1e-9, 1.0, 1e-5, "Distance of nodes from the plane");
        });
    }
    ch
}

/// "Advanced meshing" section of the mesh settings: curvature / proximity sizing, inflation layers,
/// virtual topology, periodic pairs, swept mesh and the readout of the resulting mesh. Returns true
/// when an option changed (remeshes).
fn advanced_meshing(
    ui: &mut egui::Ui,
    sp: &mut MeshSpec,
    self_id: u32,
    all_assets: &[GeometryAsset],
    st: &mut GeomEditorState,
    mesh_res: &Option<Result<Arc<Mesh>, String>>,
    dark: bool,
) -> bool {
    use omp::fe::inflation::InflationSpec;
    use omp::fe::periodic::{PeriodicSpec, PeriodicTransform};
    use omp::fe::sizing::SizingSpec;
    use omp::fe::sweep::SweepPath;
    use omp::fe::vtopo::VtopoSpec;
    let mut ch = false;
    let active = !sp.ext.is_default();
    let title = if active { "Advanced meshing (active)" } else { "Advanced meshing" };
    egui::CollapsingHeader::new(RichText::new(title).strong()).id_salt("adv_mesh").default_open(active).show(ui, |ui| {
        ui.label(RichText::new("Applied after the mesher, in the order: virtual topology, size field, inflation, periodic check. Sizing and inflation need triangle / tetrahedron / quad / hex meshes.").small().weak());

        // --- curvature / proximity sizing
        let mut on = sp.ext.sizing.is_some();
        if ui.checkbox(&mut on, "Curvature / proximity sizing").on_hover_text("Bisect elements towards a size field built from the boundary").changed() {
            sp.ext.sizing = on.then(SizingSpec::default);
            ch = true;
        }
        if let Some(sz) = sp.ext.sizing.as_mut() {
            egui::Grid::new("adv_sizing").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
                ui.label("Max size [m]");
                ch |= drag_f(ui, &mut sz.h_max, 0.0, 100.0, 1e-3, "Largest size; 0 takes the element size above");
                ui.end_row();
                ui.label("Min size [m]");
                ch |= drag_f(ui, &mut sz.h_min, 0.0, 100.0, 1e-4, "Smallest size; 0: max size / 64");
                ui.end_row();
                ui.label("Growth rate");
                ch |= drag_f(ui, &mut sz.growth, 1.0, 3.0, 0.02, "Growth rate away from small-size sources");
                ui.end_row();
                ui.label("Curvature [°/elem]");
                ch |= drag_f(ui, &mut sz.curvature_angle_deg, 0.0, 90.0, 0.5, "One element per this normal angle; 0 switches curvature sizing off");
                ui.end_row();
                ui.label("Crease [°]");
                ch |= drag_f(ui, &mut sz.crease_deg, 1.0, 179.0, 0.5, "Turns above this angle are sharp features, not curvature");
                ui.end_row();
                ui.label("Proximity [elems]");
                ch |= drag_f(ui, &mut sz.proximity_cells, 0.0, 20.0, 0.1, "Elements across a gap between opposing faces; 0 switches it off");
                ui.end_row();
                ui.label("Passes");
                ch |= drag_u(ui, &mut sz.max_passes, 1, 20);
                ui.end_row();
            });
            ch |= ui.checkbox(&mut sz.singular_corners, "Grade towards re-entrant corners").changed();
            if sz.singular_corners {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("tip size [m]").small());
                    ch |= drag_f(ui, &mut sz.singular_h_tip, 0.0, 100.0, 1e-4, "Size at the singular corner; 0: max size / 32");
                });
            }
        }

        // --- inflation
        let mut on = sp.ext.inflation.is_some();
        if ui.checkbox(&mut on, "Inflation layers").on_hover_text("Boundary-layer prisms / hexes on the wall facets").changed() {
            sp.ext.inflation = on.then(InflationSpec::default);
            ch = true;
        }
        if let Some(inf) = sp.ext.inflation.as_mut() {
            egui::Grid::new("adv_infl").num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
                ui.label("First height [m]");
                ch |= drag_f(ui, &mut inf.first_height, 0.0, 10.0, 1e-4, "First layer height; 0: derived from the total thickness");
                ui.end_row();
                ui.label("Total thickness [m]");
                ch |= drag_f(ui, &mut inf.total_thickness, 0.0, 10.0, 1e-3, "Gives the first height when that is 0, otherwise caps the sum");
                ui.end_row();
                ui.label("Growth rate");
                ch |= drag_f(ui, &mut inf.growth, 1.0, 3.0, 0.01, "Height ratio of successive layers (at least 1)");
                ui.end_row();
                ui.label("Layers");
                ch |= drag_u(ui, &mut inf.layers, 1, 50);
                ui.end_row();
                ui.label("Collision share");
                ch |= drag_f(ui, &mut inf.collision_fraction, 0.05, 1.0, 0.01, "Share of the free distance across the domain the layers may use");
                ui.end_row();
            });
            ui.label(RichText::new(if inf.wall.is_empty() { "Wall: the whole boundary" } else { "Wall: selected facets (edit via MCP)" }).small().weak());
        }

        // --- virtual topology
        let mut on = sp.ext.vtopo.is_some();
        if ui.checkbox(&mut on, "Virtual topology").on_hover_text("Merge small surface patches so they do not constrain the mesh").changed() {
            sp.ext.vtopo = on.then(VtopoSpec::default);
            ch = true;
        }
        if let Some(v) = sp.ext.vtopo.as_mut() {
            ui.horizontal(|ui| {
                ui.label(RichText::new("merge below [m² / m]").small());
                ch |= drag_f(ui, &mut v.min_size, 0.0, 100.0, 1e-6, "Merge patches smaller than this (area of solid faces, length of shell outline pieces); 0: off");
            });
            if !v.groups.is_empty() {
                ui.label(RichText::new(format!("{} merge group(s) of selectors (edit via MCP)", v.groups.len())).small().weak());
            }
        }

        // --- periodic pairs
        ui.horizontal(|ui| {
            ui.label(format!("Periodic pairs ({})", sp.ext.periodic.len()));
            if ui.small_button("+ Add").on_hover_text("Pair two faces under a translation or rotation and check the match").clicked() {
                let n = sp.ext.periodic.len() + 1;
                sp.ext.periodic.push(PeriodicSpec {
                    name: format!("pair{n}"),
                    src: vec![omp::fe::Selector::Plane { point: [0.0; 3], normal: [1.0, 0.0, 0.0], tol: 1e-6 }],
                    dst: vec![omp::fe::Selector::Plane { point: [1.0, 0.0, 0.0], normal: [1.0, 0.0, 0.0], tol: 1e-6 }],
                    transform: PeriodicTransform::Translation { d: [1.0, 0.0, 0.0] },
                    tol: 0.0,
                });
                ch = true;
            }
        });
        let mut remove = None;
        for (i, pr) in sp.ext.periodic.iter_mut().enumerate() {
            ui.push_id(("adv_per", i), |ui| {
                egui::CollapsingHeader::new(RichText::new(&pr.name).small()).id_salt("hdr").default_open(false).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("name").small());
                        ch |= ui.add(egui::TextEdit::singleline(&mut pr.name).desired_width(110.0)).changed();
                        if ui.small_button("Remove").clicked() {
                            remove = Some(i);
                        }
                    });
                    let is_rot = matches!(pr.transform, PeriodicTransform::Rotation { .. });
                    ui.horizontal(|ui| {
                        if ui.selectable_label(!is_rot, "Translation").clicked() && is_rot {
                            pr.transform = PeriodicTransform::Translation { d: [1.0, 0.0, 0.0] };
                            ch = true;
                        }
                        if ui.selectable_label(is_rot, "Rotation").clicked() && !is_rot {
                            pr.transform = PeriodicTransform::Rotation { point: [0.0; 3], axis: [0.0, 0.0, 1.0], angle_deg: 90.0 };
                            ch = true;
                        }
                    });
                    match &mut pr.transform {
                        PeriodicTransform::Translation { d } => ch |= v3_row(ui, "shift [m]", d),
                        PeriodicTransform::Rotation { point, axis, angle_deg } => {
                            ch |= v3_row(ui, "axis point [m]", point);
                            ch |= v3_row(ui, "axis dir", axis);
                            ui.horizontal(|ui| {
                                ui.label(RichText::new("angle [°]").small());
                                ch |= drag_f(ui, angle_deg, -360.0, 360.0, 0.5, "Rotation of the source face onto the target face");
                            });
                        }
                    }
                    ch |= plane_sel_row(ui, "source", &mut pr.src);
                    ch |= plane_sel_row(ui, "target", &mut pr.dst);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("match tol [m]").small());
                        ch |= drag_f(ui, &mut pr.tol, 0.0, 1.0, 1e-6, "Matching tolerance; 0: 1e-6 of the mesh diagonal");
                    });
                });
            });
        }
        if let Some(i) = remove {
            sp.ext.periodic.remove(i);
            ch = true;
        }

        // --- swept mesh
        let mut on = sp.ext.sweep.is_some();
        if ui.checkbox(&mut on, "Swept mesh from a 2D profile").on_hover_text("Replaces the volume mesher: the 2D asset's mesh is swept along a path into hexahedra / prisms").changed() {
            sp.ext.sweep = on.then(|| {
                let pa = all_assets.iter().filter(|a| a.dim == GeomDim::D2 && a.id != self_id).map(|a| a.id).min().unwrap_or(0);
                omp::fe::meshops::SweepSpec { profile_asset: pa, path: SweepPath::Line { dir: [0.0, 0.0, 1.0] }, layers: 8, grading: 1.0 }
            });
            ch = true;
        }
        if let Some(sw) = sp.ext.sweep.as_mut() {
            let mut profiles: Vec<(u32, &str)> = all_assets.iter().filter(|a| a.dim == GeomDim::D2 && a.id != self_id).map(|a| (a.id, a.name.as_str())).collect();
            profiles.sort_by(|a, b| a.1.to_lowercase().cmp(&b.1.to_lowercase()).then(a.0.cmp(&b.0)));
            if profiles.is_empty() {
                ui.label(RichText::new("No 2D geometry asset to sweep: create one first.").small().color(theme::warn(dark)));
            }
            let cur = profiles.iter().find(|p| p.0 == sw.profile_asset).map(|p| p.1.to_string()).unwrap_or_else(|| format!("#{}", sw.profile_asset));
            ui.horizontal(|ui| {
                ui.label(RichText::new("profile").small());
                egui::ComboBox::from_id_salt("adv_sweep_profile").selected_text(cur).show_ui(ui, |ui| {
                    for (id, name) in &profiles {
                        ch |= ui.selectable_value(&mut sw.profile_asset, *id, *name).changed();
                    }
                });
            });
            let is_rev = matches!(sw.path, SweepPath::Revolve { .. });
            let is_poly = matches!(sw.path, SweepPath::Polyline { .. });
            ui.horizontal(|ui| {
                if ui.selectable_label(matches!(sw.path, SweepPath::Line { .. }), "Line").clicked() && (is_rev || is_poly) {
                    sw.path = SweepPath::Line { dir: [0.0, 0.0, 1.0] };
                    ch = true;
                }
                if ui.selectable_label(is_rev, "Revolve").clicked() && !is_rev {
                    sw.path = SweepPath::Revolve { point: [0.0; 3], axis: [0.0, 1.0, 0.0], angle_deg: 90.0 };
                    ch = true;
                }
                if is_poly {
                    ui.label(RichText::new("Polyline (edit via MCP)").small().weak());
                }
            });
            match &mut sw.path {
                SweepPath::Line { dir } => ch |= v3_row(ui, "direction [m]", dir),
                SweepPath::Revolve { point, axis, angle_deg } => {
                    ch |= v3_row(ui, "axis point [m]", point);
                    ch |= v3_row(ui, "axis dir", axis);
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("angle [°]").small());
                        ch |= drag_f(ui, angle_deg, -360.0, 360.0, 0.5, "Sweep angle");
                    });
                }
                SweepPath::Polyline { .. } => {}
            }
            ui.horizontal(|ui| {
                ui.label(RichText::new("layers").small());
                ch |= drag_u(ui, &mut sw.layers, 1, 1000);
                ui.label(RichText::new("grading").small());
                ch |= drag_f(ui, &mut sw.grading, 0.1, 10.0, 0.01, "Height ratio of successive layers (1: uniform)");
            });
        }

        if ui.add_enabled(active, egui::Button::new("Reset advanced options").small()).clicked() {
            sp.ext = Default::default();
            ch = true;
        }

        // --- readout
        ui.separator();
        match mesh_res {
            Some(Ok(mesh)) => {
                let rep = st.last_report.get_or_insert_with(|| omp::fe::quality::mesh_report(mesh));
                ui.label(RichText::new(format!("{} nodes · {} elements", rep.n_nodes, rep.n_elems)).small());
                let mut line = String::new();
                for key in ["aspect_ratio", "skew_equiangle", "orthogonal_quality", "scaled_jacobian"] {
                    if let Some(s) = rep.stat(key).filter(|s| s.n > 0) {
                        if !line.is_empty() {
                            line.push_str(" · ");
                        }
                        line.push_str(&format!("{} {:.3} / {:.3}", s.label, s.min, s.max));
                    }
                }
                if !line.is_empty() {
                    ui.label(RichText::new(format!("min / max: {line}")).small());
                }
                if rep.n_inverted + rep.n_skewed + rep.n_poor_orthogonal > 0 {
                    ui.colored_label(theme::warn(dark), RichText::new(format!("{} inverted · {} skewed (>0.9) · {} poorly orthogonal", rep.n_inverted, rep.n_skewed, rep.n_poor_orthogonal)).small());
                }
                if !sp.ext.periodic.is_empty() {
                    let key = (Arc::as_ptr(mesh) as usize, sp.ext.periodic.len());
                    if st.last_periodic.as_ref().is_none_or(|c| (c.0, c.1) != key) {
                        let rows = sp.ext.periodic.iter().map(|pr| (pr.name.clone(), omp::fe::periodic::match_periodic(mesh, pr).map(|p| (p.nodes.len(), p.max_error)))).collect();
                        st.last_periodic = Some((key.0, key.1, rows));
                    }
                    if let Some((_, _, rows)) = &st.last_periodic {
                        for (name, r) in rows {
                            match r {
                                Ok((n, e)) => {
                                    ui.label(RichText::new(format!("periodic '{name}': {n} node pairs, max error {e:.3e} m")).small().color(theme::success(dark)));
                                }
                                Err(e) => {
                                    ui.label(RichText::new(format!("periodic '{name}': {e}")).small().color(theme::error(dark)));
                                }
                            }
                        }
                    }
                }
            }
            Some(Err(e)) => {
                ui.label(RichText::new(format!("Mesh failed: {e}")).small().color(theme::error(dark)));
            }
            None => {
                ui.label(RichText::new("No mesh yet").small().weak());
            }
        }
    });
    if ch {
        st.last_periodic = None;
    }
    ch
}

#[allow(clippy::too_many_arguments)]
fn step2_meshing(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    all_assets: &[GeometryAsset],
    st: &mut GeomEditorState,
    env: &ParamEnv,
    needs_mesh: bool,
    eval_res: &Option<Result<Arc<EvalOutcome>, String>>,
    mesh_res: &Option<Result<Arc<Mesh>, String>>,
) -> bool {
    let mut discrete = false;
    let dark = ui.visuals().dark_mode;

    let mut enabled = asset.mesh_spec.as_ref().is_some_and(|s| s.enabled);
    if ui.checkbox(&mut enabled, "Enable Mesh (Step 2)").changed() {
        if enabled {
            let mut sp = asset.mesh_spec.take().unwrap_or_else(|| default_mesh_spec(asset.dim));
            sp.enabled = true;
            asset.mesh_spec = Some(sp);
        } else if let Some(sp) = asset.mesh_spec.as_mut() {
            sp.enabled = false;
        }
        discrete = true;
    }
    if needs_mesh && !enabled {
        ui.horizontal_wrapped(|ui| {
            icons::show(ui, ic::WARNING, 14.0, theme::warn(dark));
            ui.label(
                RichText::new("A bound FEA component requires Step 2 meshing to be enabled.")
                    .small()
                    .color(theme::warn(dark)),
            );
        });
    } else if !needs_mesh && !enabled {
        ui.label(
            RichText::new(
                "Rigid bodies, CFD, and acoustic components work directly from Step 1 CAD/surfaces without meshing.",
            )
            .small()
            .weak(),
        );
    }

    if enabled {
        let asset_dim = asset.dim;
        let eval_ok = eval_res
            .as_ref()
            .and_then(|r| r.as_ref().ok())
            .or(st.last_good_eval.as_ref());

        // Inspect/mutate mesh_spec without mutating on read-only preset display
        let mut trigger_remesh = false;
        {
            let sp = asset.mesh_spec.get_or_insert_with(|| default_mesh_spec(asset_dim));
            let shapes = allowed_shapes(asset_dim);
            if !shapes.iter().any(|(s, _)| *s == sp.shape) {
                sp.shape = shapes[0].0;
            }
            let (mut disp_size, mut disp_min_size, mut disp_growth) = if let Some(preset) = sp.preset
                && let Some(outcome) = eval_ok
            {
                auto_mesh_params(asset_dim, outcome, sp.shape, preset)
            } else {
                (sp.size, sp.min_size, sp.growth)
            };

            let cur_label = shapes.iter().find(|(s, _)| *s == sp.shape).map(|x| x.1).unwrap_or("Shape");
            let preset_label = match sp.preset {
                Some(p) => p.label(),
                None => "Custom",
            };

            ui.label(RichText::new(format!("Mesh density: {preset_label}")).small().strong());
            ui.horizontal_wrapped(|ui| {
                ui.spacing_mut().item_spacing = vec2(3.0, 3.0);
                for preset in MeshPreset::ALL {
                    let on = sp.preset == Some(preset);
                    if ui.selectable_label(on, preset.label()).clicked() {
                        sp.preset = Some(preset);
                        discrete = true;
                    }
                }
            });
            ui.add_space(4.0);

            egui::Grid::new("mesh_spec_grid").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
                ui.label("Element shape");
                egui::ComboBox::from_id_salt("mesh_elem_shape")
                    .selected_text(cur_label)
                    .width(180.0)
                    .show_ui(ui, |ui| {
                        for &(s, lbl) in shapes {
                            if ui.selectable_value(&mut sp.shape, s, lbl).changed() {
                                discrete = true;
                            }
                        }
                    });
                ui.end_row();

                ui.label("Element size [m]");
                let sz_spd = (disp_size * 0.02).max(1e-5);
                if super::numfield::bounded_drag(ui, &mut disp_size, (1e-6) as f64, (100.0) as f64, |dv| dv.speed(sz_spd).max_decimals(5))
                    .changed()
                {
                    sp.preset = None;
                    sp.size = disp_size;
                    sp.min_size = disp_min_size.min(disp_size);
                    sp.growth = disp_growth;
                }
                ui.end_row();

                ui.label("Min size [m]");
                let msz_spd = (disp_min_size * 0.02).max(1e-5);
                if super::numfield::bounded_drag(ui, &mut disp_min_size, (1e-7) as f64, (100.0) as f64, |dv| dv.speed(msz_spd).max_decimals(5))
                    .changed()
                {
                    sp.preset = None;
                    sp.size = disp_size;
                    sp.min_size = disp_min_size.min(disp_size);
                    sp.growth = disp_growth;
                }
                ui.end_row();

                ui.label("Growth rate");
                if super::numfield::bounded_drag(ui, &mut disp_growth, (1.0) as f64, (3.0) as f64, |dv| dv.speed(0.02).max_decimals(3))
                    .changed()
                {
                    sp.preset = None;
                    sp.size = disp_size;
                    sp.min_size = disp_min_size.min(disp_size);
                    sp.growth = disp_growth;
                }
                ui.end_row();

                ui.label("Crease angle [°]");
                super::numfield::bounded_drag(ui, &mut sp.crease_angle, (1.0) as f64, (179.0) as f64, |dv| dv.speed(0.5).max_decimals(1));
                ui.end_row();
            });
            ui.checkbox(&mut sp.auto_refine, "Auto-refine curved & small features");
            if advanced_meshing(ui, sp, asset.id, all_assets, st, mesh_res, dark) {
                discrete = true;
            }

            ui.horizontal(|ui| {
                if ui.button("Mesh Now").on_hover_text("Invalidate mesh cache and force a fresh remesh").clicked() {
                    trigger_remesh = true;
                }
                if st.mesh_job.is_some() {
                    ui.spinner();
                    ui.label(RichText::new("Meshing…").small());
                }
            });
        }

        if trigger_remesh {
            if let Some(sp) = asset.mesh_spec.as_ref() {
                invalidate_mesh_cache(asset, sp, env, Some(all_assets));
            }
            st.last_mesh_key.clear();
            st.last_mesh = None;
            st.last_quality = None;
            st.last_report = None;
            st.mesh_failed = None;
            st.resolved_key = 0;
            st.mesh_render_cache = None;
            st.mesh_2d_cache = None;
            st.mesh_now = true;
            ui.ctx().request_repaint();
        }

        ui.separator();
        match mesh_res {
            Some(Ok(mesh)) => {
                let q = st.last_quality.get_or_insert_with(|| compute_mesh_quality(mesh));
                ui.label(RichText::new("Mesh Diagnostics").strong());
                ui.label(
                    RichText::new(format!("{} nodes · {} elements ({:?})", q.n_nodes, q.n_elems, mesh.shape))
                        .small(),
                );
                ui.label(
                    RichText::new(format!(
                        "Scaled Jacobian: min {:.3} · mean {:.3}{}",
                        q.min_jacobian,
                        q.mean_jacobian,
                        if q.min_dihedral_deg > 0.0 {
                            format!(" · min dihedral {:.1}°", q.min_dihedral_deg)
                        } else {
                            String::new()
                        }
                    ))
                    .small(),
                );
                for w in q.warnings.iter().chain(&mesh.warnings) {
                    ui.horizontal_wrapped(|ui| {
                        icons::show(ui, ic::WARNING, 13.0, theme::warn(dark));
                        ui.label(RichText::new(w).small().color(theme::warn(dark)));
                    });
                }

                let rep = st.last_report.get_or_insert_with(|| omp::fe::quality::mesh_report(mesh));
                if rep.n_inverted > 0 {
                    ui.colored_label(theme::error(dark), format!("{} inverted or degenerate element(s)", rep.n_inverted));
                }
                egui::CollapsingHeader::new(RichText::new("Quality histograms").small()).default_open(false).show(ui, |ui| {
                    for s in rep.stats.iter().filter(|s| s.n > 0) {
                        ui.label(RichText::new(format!("{}: min {:.3} · mean {:.3} · max {:.3}", s.label, s.min, s.mean, s.max)).small());
                        let (rect, resp) = ui.allocate_exact_size(egui::vec2(180.0, 26.0), egui::Sense::hover());
                        let top = s.counts.iter().copied().max().unwrap_or(1).max(1) as f32;
                        let w = rect.width() / s.counts.len() as f32;
                        for (i, c) in s.counts.iter().enumerate() {
                            let h = rect.height() * (*c as f32 / top);
                            let bar = egui::Rect::from_min_max(egui::pos2(rect.left() + i as f32 * w + 1.0, rect.bottom() - h), egui::pos2(rect.left() + (i + 1) as f32 * w - 1.0, rect.bottom()));
                            ui.painter().rect_filled(bar, 0.0, ui.visuals().selection.bg_fill);
                        }
                        resp.on_hover_text(format!("{} element(s); range {} .. {}; bins {:?}", s.n, s.lo, s.hi, s.counts));
                    }
                });

                ui.separator();
                ui.label(RichText::new("Interface Node Overrides").strong());
                if let Some(ref err) = st.resolved_err {
                    ui.colored_label(theme::error(dark), format!("Interface resolution error: {err}"));
                }
                if asset.interfaces.is_empty() {
                    ui.label(RichText::new("Add an interface in Step 1 to edit its mesh nodes.").small().weak());
                } else {
                    let cur_name = st
                        .selected_iface
                        .clone()
                        .unwrap_or_else(|| asset.interfaces[0].name.clone());
                    ui.horizontal(|ui| {
                        ui.label("Interface");
                        egui::ComboBox::from_id_salt("node_edit_iface")
                            .selected_text(&cur_name)
                            .show_ui(ui, |ui| {
                                for iface in &asset.interfaces {
                                    if ui
                                        .selectable_value(
                                            &mut st.selected_iface,
                                            Some(iface.name.clone()),
                                            &iface.name,
                                        )
                                        .changed()
                                    {
                                        st.pick_mode = GeomPickMode::None;
                                    }
                                }
                            });
                    });
                    ui.checkbox(&mut st.node_edit, (icons::atom(ic::BRUSH), "Node Edit mode"));
                    if st.node_edit {
                        ui.horizontal(|ui| {
                            ui.selectable_value(&mut st.node_edit_mode, NodeEditMode::Click, "Click");
                            ui.selectable_value(&mut st.node_edit_mode, NodeEditMode::Brush, "Brush");
                            ui.selectable_value(&mut st.node_edit_mode, NodeEditMode::BoxSelect, "Box Select");
                        });
                        ui.horizontal(|ui| {
                            ui.selectable_value(
                                &mut st.node_polarity,
                                true,
                                RichText::new("+ Add").color(theme::success(dark)),
                            );
                            ui.selectable_value(
                                &mut st.node_polarity,
                                false,
                                RichText::new("− Remove").color(theme::error(dark)),
                            );
                            if st.node_edit_mode == NodeEditMode::Brush {
                                ui.label("r");
                                let spd = (st.brush_radius * 0.02).max(1e-5);
                                if super::numfield::bounded_drag(ui, &mut st.brush_radius, (1e-6) as f64, (1e4) as f64, |dv| dv.speed(spd)
                                            
                                            .suffix(" m")
                                            .max_decimals(5),)
                                    .changed()
                                {
                                    st.brush_radius_custom = true;
                                }
                            }
                        });
                    }
                    let resolved_sel = st.resolved_ifaces.iter().find(|r| r.name == cur_name);
                    let auto_n = resolved_sel.map(|r| r.auto_nodes.len()).unwrap_or(0);
                    let total_n = resolved_sel.map(|r| r.nodes.len()).unwrap_or(0);
                    let (add_n, rem_n) = asset
                        .node_overrides
                        .iter()
                        .find(|o| o.interface_name == cur_name)
                        .map(|o| (o.add_nodes.len(), o.remove_nodes.len()))
                        .unwrap_or((0, 0));
                    ui.label(
                        RichText::new(format!(
                            "Auto: {auto_n}  ·  + Added: {add_n}  ·  − Removed: {rem_n}  ·  Final: {total_n}"
                        ))
                        .small(),
                    );
                    if let Some(r) = resolved_sel {
                        for um in &r.unmapped_overrides {
                            ui.horizontal_wrapped(|ui| {
                                icons::show(ui, ic::WARNING, 13.0, theme::warn(dark));
                                ui.label(RichText::new(um).small().color(theme::warn(dark)));
                            });
                        }
                    }
                    if (add_n > 0 || rem_n > 0) && ui.small_button("Clear overrides").clicked() {
                        asset.node_overrides.retain(|o| o.interface_name != cur_name);
                        st.resolved_key = 0;
                        discrete = true;
                    }
                }
            }
            Some(Err(e)) => {
                ui.colored_label(theme::error(dark), format!("Meshing failed: {e}"));
                if ui.button("Retry").clicked() {
                    st.mesh_failed = None;
                    st.mesh_now = true;
                }
            }
            None => {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Preparing mesh…");
                });
            }
        }
    }

    discrete
}

// ============================================================================
// Viewport (Right panel): 3D/1D View3D or 2D orthographic sketch/mesh canvas
// ============================================================================

pub(crate) fn sync_model_preview_ghost(
    st: &mut GeomEditorState,
    preview: Option<&omp::run::Preview>,
    preview_rev: u64,
) {
    if !st.show_model_preview {
        if st.preview_ghost_rev.is_some() || !st.view3d.comp_appearances.is_empty() {
            st.view3d.comp_appearances.clear();
            st.preview_ghost_rev = None;
            st.preview_bounds = None;
        }
        return;
    }
    let Some(p) = preview else {
        if st.preview_ghost_rev.is_some() || !st.view3d.comp_appearances.is_empty() {
            st.view3d.comp_appearances.clear();
            st.preview_ghost_rev = None;
            st.preview_bounds = None;
        }
        return;
    };
    if st.preview_ghost_rev == Some(preview_rev) {
        return;
    }
    st.view3d.comp_appearances.clear();
    for v in &p.visuals {
        match v {
            Visual::Body { comp, color, .. } | Visual::Mesh { comp, color, .. } => {
                st.view3d.comp_appearances.entry(*comp).or_insert_with(|| {
                    omp::materials::MaterialAppearance {
                        color: [color[0], color[1], color[2], 255],
                        metallic: 0.0,
                        roughness: 0.75,
                        opacity: MODEL_PREVIEW_OPACITY,
                        ..Default::default()
                    }
                });
            }
            _ => {}
        }
    }
    st.preview_bounds = omp::render::scene::bbox_with(&p.visuals, &p.snap, p.cfd.bounds, None, None);
    st.preview_ghost_rev = Some(preview_rev);
}

pub(crate) fn union_bounds(
    a: Option<([f64; 3], [f64; 3])>,
    b: Option<([f64; 3], [f64; 3])>,
) -> Option<([f64; 3], [f64; 3])> {
    match (a, b) {
        (Some((al, ah)), Some((bl, bh))) => Some((
            [al[0].min(bl[0]), al[1].min(bl[1]), al[2].min(bl[2])],
            [ah[0].max(bh[0]), ah[1].max(bh[1]), ah[2].max(bh[2])],
        )),
        (Some(x), None) | (None, Some(x)) => Some(x),
        (None, None) => None,
    }
}

pub(crate) fn append_model_preview_cfd(
    p: &omp::run::Preview,
    dark: bool,
    lines3d: &mut Vec<([f64; 3], [f64; 3], Color32)>,
    surfaces: &mut Vec<(Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<Color32>, bool)>,
) {
    let fade = |c: [u8; 4]| {
        let a = ((c[3] as f32) * 0.55).round().clamp(0.0, 255.0) as u8;
        Color32::from_rgba_unmultiplied(c[0], c[1], c[2], a)
    };
    let box_c = fade(omp::cfd::scene::box_rgba(dark));
    lines3d.extend(p.cfd.edges.iter().map(|(a, b)| (*a, *b, box_c)));
    lines3d.extend(p.cfd.lines.iter().map(|(a, b, c)| (*a, *b, fade(*c))));
    surfaces.extend(p.cfd.faces.iter().map(|(v, t, c)| {
        let cols: Vec<Color32> = c.iter().map(|x| fade(*x)).collect();
        (v.clone(), t.clone(), cols, false)
    }));
}

fn viewport_panel(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    st: &mut GeomEditorState,
    env: &ParamEnv,
    eval_res: &Option<Result<Arc<EvalOutcome>, String>>,
    mesh_res: &Option<Result<Arc<Mesh>, String>>,
    mat_tint: Option<Color32>,
    model_preview: Option<&omp::run::Preview>,
    preview_rev: u64,
) -> bool {
    if asset.dim == GeomDim::D2 {
        return viewport_2d(ui, asset, st, env, eval_res, mesh_res);
    }
    viewport_3d(ui, asset, st, eval_res, mesh_res, mat_tint, model_preview, preview_rev)
}

fn preview_bounds(prev: &omp::geom::PreviewMesh) -> Option<([f64; 3], [f64; 3])> {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in prev.verts.iter().chain(&prev.edge_pts).chain(&prev.vertices) {
        if !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    lo[0].is_finite().then_some((lo, hi))
}

fn mesh_bounds(mesh: &Mesh) -> Option<([f64; 3], [f64; 3])> {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in &mesh.nodes {
        if !p.iter().all(|v| v.is_finite()) {
            continue;
        }
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    lo[0].is_finite().then_some((lo, hi))
}

/// Keeps the 3D preview camera orbiting around the center of the evaluated / imported geometry
/// without refitting zoom/angles during parameter edits.
fn sync_orbit_center(st: &mut GeomEditorState, bounds: Option<([f64; 3], [f64; 3])>) -> Option<[f64; 3]> {
    let (lo, hi) = bounds?;
    let center = [
        (lo[0] + hi[0]) * 0.5,
        (lo[1] + hi[1]) * 0.5,
        (lo[2] + hi[2]) * 0.5,
    ];
    if st.fit_requested || !st.view3d.fitted {
        st.view3d.fit_box(lo, hi);
        st.fit_requested = false;
    }
    Some(center)
}

/// Zero-allocation deterministic hash of a `GeomSelector` for gizmo cache invalidation.
fn hash_geom_selector(s: &GeomSelector, h: &mut impl Hasher) {
    std::mem::discriminant(s).hash(h);
    match s {
        GeomSelector::CadFace { feature, face } => {
            feature.hash(h);
            face.hash(h);
        }
        GeomSelector::CadEdge { feature, edge } => {
            feature.hash(h);
            edge.hash(h);
        }
        GeomSelector::CadVertex { feature, vertex } => {
            feature.hash(h);
            vertex.hash(h);
        }
        GeomSelector::Tangent { seed, angle_deg } => {
            for x in seed {
                x.to_bits().hash(h);
            }
            angle_deg.to_bits().hash(h);
        }
        GeomSelector::TangentEdge { seed, angle_deg, crease } => {
            for x in seed {
                x.to_bits().hash(h);
            }
            angle_deg.to_bits().hash(h);
            crease.to_bits().hash(h);
        }
        GeomSelector::Plane { point, normal, tol } => {
            for x in point.iter().chain(normal.iter()) {
                x.to_bits().hash(h);
            }
            tol.to_bits().hash(h);
        }
        GeomSelector::Box { min, max } => {
            for x in min.iter().chain(max.iter()) {
                x.to_bits().hash(h);
            }
        }
        GeomSelector::Sphere { center, radius } => {
            for x in center {
                x.to_bits().hash(h);
            }
            radius.to_bits().hash(h);
        }
        GeomSelector::Paint { pts, radius } => {
            pts.len().hash(h);
            for p in pts {
                for x in p {
                    x.to_bits().hash(h);
                }
            }
            radius.to_bits().hash(h);
        }
        GeomSelector::Nearest { point } => {
            for x in point {
                x.to_bits().hash(h);
            }
        }
        GeomSelector::Region { name } => name.hash(h),
        GeomSelector::All => {}
    }
}

fn step1_gizmos_for_3d<'a>(
    st: &'a mut GeomEditorState,
    asset: &GeometryAsset,
    prev: &omp::geom::PreviewMesh,
    eval_key: u64,
    bounds: Option<([f64; 3], [f64; 3])>,
    dark: bool,
) -> &'a Step1GizmoCache {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    eval_key.hash(&mut h);
    dark.hash(&mut h);
    st.pick_mode.hash(&mut h);
    if let GeomPickMode::PickFeatureEdges(fid) = st.pick_mode {
        if let Some(f) = asset.features.iter().find(|f| f.id == fid) {
            match &f.shape {
                GeomOp::Fillet { edge_ids, .. } | GeomOp::Chamfer { edge_ids, .. } => {
                    edge_ids.hash(&mut h);
                }
                _ => {}
            }
        }
    } else if let Some(ref iname) = st.selected_iface
        && let Some(iface) = asset.interfaces.iter().find(|i| &i.name == iname)
    {
        iface.name.hash(&mut h);
        iface.selectors.len().hash(&mut h);
        for sel in &iface.selectors {
            hash_geom_selector(sel, &mut h);
        }
    }
    let cache_key = h.finish();

    if st.gizmo_cache.as_ref().is_some_and(|c| c.key == cache_key) {
        return st.gizmo_cache.as_ref().unwrap();
    }

    let mut hl_faces = Vec::new();
    let mut hl_edges = Vec::new();
    let mut hl_verts = Vec::new();
    let mut lines3d = Vec::new();
    let mut points = Vec::new();

    let diag = bounds
        .map(|(lo, hi)| omp::fe::geom::dist(lo, hi))
        .filter(|d| d.is_finite() && *d > 1e-9)
        .unwrap_or(1.0);

    if let GeomPickMode::PickFeatureEdges(fid) = st.pick_mode {
        if let Some(f) = asset.features.iter().find(|f| f.id == fid) {
            match &f.shape {
                GeomOp::Fillet { edge_ids, .. } | GeomOp::Chamfer { edge_ids, .. } => {
                    hl_edges.extend(edge_ids.iter().copied());
                }
                _ => {}
            }
        }
    } else if let Some(ref iname) = st.selected_iface
        && let Some(iface) = asset.interfaces.iter().find(|i| &i.name == iname)
    {
        for s in &iface.selectors {
            match s {
                GeomSelector::CadFace { face, .. } => hl_faces.push(*face),
                GeomSelector::CadEdge { edge, .. } => hl_edges.push(*edge),
                GeomSelector::CadVertex { vertex, .. } => hl_verts.push(*vertex),
                GeomSelector::All => {
                    let mut fset: HashSet<u32> = HashSet::new();
                    for &fid in &prev.face_ids {
                        if fset.insert(fid) {
                            hl_faces.push(fid);
                        }
                    }
                    if prev.tris.is_empty() {
                        let mut eset: HashSet<u32> = HashSet::new();
                        for &eid in &prev.edge_ids {
                            if eset.insert(eid) {
                                hl_edges.push(eid);
                            }
                        }
                    }
                }
                GeomSelector::Nearest { point } => {
                    points.push((*point, theme::iface_active(dark), 6.5));
                    if let Some((vi, _)) = prev
                        .vertices
                        .iter()
                        .enumerate()
                        .map(|(vi, &v)| (vi, omp::fe::geom::dist(v, *point)))
                        .min_by(|a, b| a.1.total_cmp(&b.1))
                    {
                        hl_verts.push(vi as u32);
                    }
                }
                GeomSelector::Tangent { seed, angle_deg } => {
                    points.push((*seed, theme::iface_active(dark), 6.0));
                    hl_faces.extend(preview_tangent_faces(prev, *seed, *angle_deg));
                }
                GeomSelector::TangentEdge { seed, angle_deg, .. } => {
                    points.push((*seed, theme::iface_active(dark), 6.0));
                    hl_edges.extend(preview_tangent_edges(prev, *seed, *angle_deg));
                }
                GeomSelector::Plane { point, normal, tol } => {
                    let col = theme::gizmo_plane(dark);
                    let n = omp::fe::geom::unit(*normal);
                    let up = if n[2].abs() < 0.9 { [0.0, 0.0, 1.0] } else { [1.0, 0.0, 0.0] };
                    let u = omp::fe::geom::unit(omp::fe::geom::cross(n, up));
                    let v = omp::fe::geom::cross(n, u);
                    let hs = (diag * 0.45).max(0.02);
                    let p00 = omp::fe::geom::add(*point, omp::fe::geom::add(omp::fe::geom::scale(u, -hs), omp::fe::geom::scale(v, -hs)));
                    let p10 = omp::fe::geom::add(*point, omp::fe::geom::add(omp::fe::geom::scale(u, hs), omp::fe::geom::scale(v, -hs)));
                    let p11 = omp::fe::geom::add(*point, omp::fe::geom::add(omp::fe::geom::scale(u, hs), omp::fe::geom::scale(v, hs)));
                    let p01 = omp::fe::geom::add(*point, omp::fe::geom::add(omp::fe::geom::scale(u, -hs), omp::fe::geom::scale(v, hs)));
                    lines3d.push((p00, p10, col));
                    lines3d.push((p10, p11, col));
                    lines3d.push((p11, p01, col));
                    lines3d.push((p01, p00, col));
                    lines3d.push((p00, p11, col.gamma_multiply(0.5)));
                    lines3d.push((p10, p01, col.gamma_multiply(0.5)));
                    lines3d.push((*point, omp::fe::geom::add(*point, omp::fe::geom::scale(n, hs * 0.5)), col));
                    points.push((*point, col, 5.0));

                    let eff_tol = tol.max(1e-5 * diag);
                    hl_faces.extend(preview_plane_faces(prev, *point, n, eff_tol));
                }
                GeomSelector::Box { min, max } => {
                    let col = theme::gizmo_box(dark);
                    let c = [
                        [min[0], min[1], min[2]],
                        [max[0], min[1], min[2]],
                        [max[0], max[1], min[2]],
                        [min[0], max[1], min[2]],
                        [min[0], min[1], max[2]],
                        [max[0], min[1], max[2]],
                        [max[0], max[1], max[2]],
                        [min[0], max[1], max[2]],
                    ];
                    for (a, b) in [
                        (0, 1), (1, 2), (2, 3), (3, 0),
                        (4, 5), (5, 6), (6, 7), (7, 4),
                        (0, 4), (1, 5), (2, 6), (3, 7),
                    ] {
                        lines3d.push((c[a], c[b], col));
                    }
                }
                GeomSelector::Sphere { center, radius } => {
                    let col = theme::gizmo_sphere(dark);
                    let r = radius.abs();
                    let n = 24usize;
                    for plane in 0..3 {
                        for k in 0..n {
                            let a0 = std::f64::consts::TAU * (k as f64) / (n as f64);
                            let a1 = std::f64::consts::TAU * ((k + 1) as f64) / (n as f64);
                            let pt = |ang: f64| -> [f64; 3] {
                                let (s, c) = ang.sin_cos();
                                match plane {
                                    0 => [center[0] + r * c, center[1] + r * s, center[2]],
                                    1 => [center[0] + r * c, center[1], center[2] + r * s],
                                    _ => [center[0], center[1] + r * c, center[2] + r * s],
                                }
                            };
                            lines3d.push((pt(a0), pt(a1), col));
                        }
                    }
                    points.push((*center, col, 4.5));
                }
                GeomSelector::Paint { pts, .. } => {
                    for &p in pts {
                        points.push((p, theme::iface_active(dark), 4.5));
                    }
                }
                GeomSelector::Region { .. } => {}
            }
        }
    }

    st.gizmo_cache = Some(Step1GizmoCache {
        key: cache_key,
        hl_faces,
        hl_edges,
        hl_verts,
        lines3d,
        points,
    });
    st.gizmo_cache.as_ref().unwrap()
}

fn preview_plane_faces(prev: &omp::geom::PreviewMesh, pt: [f64; 3], n: [f64; 3], tol: f64) -> Vec<u32> {
    let mut all_ok: HashMap<u32, bool> = HashMap::new();
    for (ti, t) in prev.tris.iter().enumerate() {
        let fid = prev.face_ids.get(ti).copied().unwrap_or(0);
        let ok = t.iter().all(|&vi| {
            prev.verts
                .get(vi as usize)
                .is_some_and(|p| omp::fe::geom::dot(omp::fe::geom::sub(*p, pt), n).abs() <= tol)
        });
        let entry = all_ok.entry(fid).or_insert(true);
        if !ok {
            *entry = false;
        }
    }
    all_ok.into_iter().filter_map(|(fid, ok)| ok.then_some(fid)).collect()
}

fn preview_tangent_faces(prev: &omp::geom::PreviewMesh, seed: [f64; 3], angle_deg: f64) -> Vec<u32> {
    if prev.tris.is_empty() {
        return Vec::new();
    }
    let cos_lim = angle_deg.clamp(0.0, 180.0).to_radians().cos();
    let tri_norm = |t: &[u32; 3]| -> [f64; 3] {
        let a = prev.verts[t[0] as usize];
        let b = prev.verts[t[1] as usize];
        let c = prev.verts[t[2] as usize];
        omp::fe::geom::unit(omp::fe::geom::cross(omp::fe::geom::sub(b, a), omp::fe::geom::sub(c, a)))
    };
    let mut start_tri = None;
    let mut best_d = f64::INFINITY;
    for (ti, t) in prev.tris.iter().enumerate() {
        let a = prev.verts[t[0] as usize];
        let b = prev.verts[t[1] as usize];
        let c = prev.verts[t[2] as usize];
        let cen = [(a[0] + b[0] + c[0]) / 3.0, (a[1] + b[1] + c[1]) / 3.0, (a[2] + b[2] + c[2]) / 3.0];
        let d = omp::fe::geom::dist(cen, seed);
        if d < best_d {
            best_d = d;
            start_tri = Some(ti);
        }
    }
    let Some(s0) = start_tri else {
        return Vec::new();
    };
    let norms: Vec<[f64; 3]> = prev.tris.iter().map(tri_norm).collect();
    let mut edge_tris: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (ti, t) in prev.tris.iter().enumerate() {
        for k in 0..3 {
            let (u, v) = (t[k], t[(k + 1) % 3]);
            edge_tris.entry((u.min(v), u.max(v))).or_default().push(ti);
        }
    }
    let mut vis = vec![false; prev.tris.len()];
    let mut q = VecDeque::new();
    vis[s0] = true;
    q.push_back(s0);
    let mut fids = HashSet::new();
    while let Some(ti) = q.pop_front() {
        if let Some(&fid) = prev.face_ids.get(ti) {
            fids.insert(fid);
        }
        let t = prev.tris[ti];
        for k in 0..3 {
            let (u, v) = (t[k], t[(k + 1) % 3]);
            if let Some(nbrs) = edge_tris.get(&(u.min(v), u.max(v))) {
                for &nj in nbrs {
                    if !vis[nj] && omp::fe::geom::dot(norms[ti], norms[nj]) >= cos_lim {
                        vis[nj] = true;
                        q.push_back(nj);
                    }
                }
            }
        }
    }
    fids.into_iter().collect()
}

fn preview_tangent_edges(prev: &omp::geom::PreviewMesh, seed: [f64; 3], angle_deg: f64) -> Vec<u32> {
    if prev.edge_segs.is_empty() {
        return Vec::new();
    }
    let cos_lim = angle_deg.clamp(0.0, 180.0).to_radians().cos();
    let mut start_seg = None;
    let mut best_d = f64::INFINITY;
    for (si, &[a, b]) in prev.edge_segs.iter().enumerate() {
        let (Some(&pa), Some(&pb)) = (prev.edge_pts.get(a as usize), prev.edge_pts.get(b as usize)) else {
            continue;
        };
        let mid = omp::fe::geom::scale(omp::fe::geom::add(pa, pb), 0.5);
        let d = omp::fe::geom::dist(mid, seed);
        if d < best_d {
            best_d = d;
            start_seg = Some(si);
        }
    }
    let Some(s0) = start_seg else {
        return Vec::new();
    };
    let mut vert_segs: HashMap<u32, Vec<usize>> = HashMap::new();
    for (si, &[a, b]) in prev.edge_segs.iter().enumerate() {
        vert_segs.entry(a).or_default().push(si);
        vert_segs.entry(b).or_default().push(si);
    }
    let dir_of = |si: usize| -> [f64; 3] {
        let [a, b] = prev.edge_segs[si];
        omp::fe::geom::unit(omp::fe::geom::sub(prev.edge_pts[b as usize], prev.edge_pts[a as usize]))
    };
    let mut vis = vec![false; prev.edge_segs.len()];
    let mut q = VecDeque::new();
    vis[s0] = true;
    q.push_back(s0);
    let mut eids = HashSet::new();
    while let Some(si) = q.pop_front() {
        if let Some(&eid) = prev.edge_ids.get(si) {
            eids.insert(eid);
        }
        let d0 = dir_of(si);
        for v in prev.edge_segs[si] {
            if let Some(nbrs) = vert_segs.get(&v) {
                for &sj in nbrs {
                    if !vis[sj] && omp::fe::geom::dot(d0, dir_of(sj)).abs() >= cos_lim {
                        vis[sj] = true;
                        q.push_back(sj);
                    }
                }
            }
        }
    }
    eids.into_iter().collect()
}

fn viewport_3d(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    st: &mut GeomEditorState,
    eval_res: &Option<Result<Arc<EvalOutcome>, String>>,
    mesh_res: &Option<Result<Arc<Mesh>, String>>,
    mat_tint: Option<Color32>,
    model_preview: Option<&omp::run::Preview>,
    preview_rev: u64,
) -> bool {
    let mut discrete = false;
    let dark = ui.visuals().dark_mode;
    // Contextual viewport controls only (`Fit` / `Persp` / `Ortho` live in `geom_nav`'s overlay bar)
    let show_ctx_bar = st.step == GeomStep::Setup || st.pick_mode != GeomPickMode::None;
    if show_ctx_bar {
        ui.horizontal_wrapped(|ui| {
            if st.step == GeomStep::Setup {
                ui.checkbox(&mut st.show_edges, "Edges");
                ui.checkbox(&mut st.show_vertices, "Vertices");
            }
            if st.pick_mode != GeomPickMode::None
                && ui.small_button("Done picking (Esc)").clicked()
            {
                st.pick_mode = GeomPickMode::None;
            }
        });
    }

    if st.step == GeomStep::Meshing
        && let Some(Ok(mesh)) = mesh_res
    {
        return viewport_3d_mesh(ui, asset, st, mesh, mat_tint, model_preview, preview_rev);
    }

    // Keep last_good_eval rendered with error banner instead of blanking 3D view
    let eval_err = eval_res.as_ref().and_then(|r| r.as_ref().err());
    if let Some(err) = eval_err {
        ui.horizontal_wrapped(|ui| {
            icons::show(ui, ic::ERROR, 14.0, theme::error(dark));
            ui.label(
                RichText::new(if st.last_good_eval.is_some() {
                    format!("Geometry error (showing last valid preview): {err}")
                } else {
                    format!("Geometry error: {err}")
                })
                .small()
                .color(theme::error(dark)),
            );
        });
    }

    let outcome_opt = eval_res
        .as_ref()
        .and_then(|r| r.as_ref().ok())
        .or(st.last_good_eval.as_ref())
        .cloned();

    let Some(outcome) = outcome_opt else {
        ui.centered_and_justified(|ui| {
            ui.label(
                RichText::new(if eval_err.is_some() {
                    "Fix geometry errors to preview."
                } else {
                    "Evaluating geometry…"
                })
                .weak(),
            );
        });
        return false;
    };

    let prev = &outcome.preview;
    if st.eval_bounds_key != st.eval_key || st.eval_bounds.is_none() {
        st.eval_bounds = preview_bounds(prev);
        st.eval_bounds_key = st.eval_key;
    }
    let bounds = st.eval_bounds;
    let active_preview = st.show_model_preview.then_some(model_preview).flatten();
    let nav_bounds = if active_preview.is_some() {
        union_bounds(bounds, st.preview_bounds)
    } else {
        bounds
    };
    let orbit_center = if active_preview.is_some() {
        if (st.fit_requested || !st.view3d.fitted)
            && let Some((lo, hi)) = nav_bounds
        {
            st.view3d.fit_box(lo, hi);
            st.fit_requested = false;
        }
        None
    } else {
        sync_orbit_center(st, bounds)
    };

    let pick_mode = match st.pick_mode {
        GeomPickMode::PickFace | GeomPickMode::TangentChain => Some(PickEntityKind::Face),
        GeomPickMode::PickEdge
        | GeomPickMode::TangentEdge
        | GeomPickMode::PickFeatureEdges(_) => Some(PickEntityKind::Edge),
        GeomPickMode::PickPoint => Some(PickEntityKind::Vertex),
        GeomPickMode::None => None,
    };

    let pick_points: Vec<([f64; 3], u32)> = if st.pick_mode == GeomPickMode::PickPoint {
        prev.vertices
            .iter()
            .enumerate()
            .map(|(vi, &p)| (p, PickSubId::new(PickEntityKind::Vertex, vi as u32).pack()))
            .collect()
    } else {
        Vec::new()
    };

    let eval_k = st.eval_key;
    let (hl_faces, hl_edges, hl_verts, mut lines3d, points) = {
        let g = step1_gizmos_for_3d(st, asset, prev, eval_k, bounds, dark);
        (
            g.hl_faces.clone(),
            g.hl_edges.clone(),
            g.hl_verts.clone(),
            g.lines3d.clone(),
            g.points.clone(),
        )
    };
    let mut surfaces = Vec::new();
    if let Some(p) = active_preview {
        append_model_preview_cfd(p, dark, &mut lines3d, &mut surfaces);
    }

    let cad = CadPreview {
        mesh: prev,
        base_color: if asset.dim == GeomDim::D1 {
            theme::geom_line_preview(dark)
        } else {
            mat_tint.unwrap_or_else(|| theme::geom_solid_preview(dark))
        },
        face_colors: &[],
        highlight_faces: &hl_faces,
        highlight_edges: &hl_edges,
        highlight_vertices: &hl_verts,
        pick_mode,
        show_edges: st.show_edges
            || asset.dim == GeomDim::D1
            || matches!(st.pick_mode, GeomPickMode::PickFeatureEdges(_)),
        show_vertices: st.show_vertices || st.pick_mode == GeomPickMode::PickPoint,
    };

    let hint = match st.pick_mode {
        GeomPickMode::None => "drag or middle-drag: orbit · shift+drag: pan · wheel: zoom to cursor · middle double-click: fit",
        GeomPickMode::PickFace => "click a face to add CadFace selector · Esc: done · drag: orbit",
        GeomPickMode::PickEdge => "click an edge to add CadEdge selector · Esc: done · drag: orbit",
        GeomPickMode::PickPoint => "click a vertex to add CadVertex selector · Esc: done · drag: orbit",
        GeomPickMode::TangentChain => "click a surface to add Tangent Chain selector · Esc: done · drag: orbit",
        GeomPickMode::TangentEdge => "click an edge/surface to add Tangent Edge selector · Esc: done · drag: orbit",
        GeomPickMode::PickFeatureEdges(_) => "click an edge to toggle it on this Fillet/Chamfer · Esc: done · drag: orbit",
    };

    let empty_snap = Snapshot::default();
    let (vis_slice, snap_ref, extra_bounds) = if let Some(p) = active_preview {
        (p.visuals.as_slice(), &p.snap, p.cfd.bounds)
    } else {
        (&[][..], &empty_snap, None)
    };
    let opts = DrawOpts {
        cad_preview: Some(&cad),
        pick_points: &pick_points,
        lines3d,
        surfaces,
        points,
        bounds: extra_bounds,
        hint: Some(hint.into()),
        orbit_center,
        ..Default::default()
    };
    st.view3d.ext_nav = true;
    let nav_rect = super::geom_nav::viewport_rect(ui);
    super::geom_nav::begin(ui, &mut st.view3d, &mut st.solidcraft.nav, nav_rect, nav_bounds, false);
    let mut ev = st.view3d.show(ui, vis_slice, snap_ref, &opts);
    super::geom_nav::finish(ui, &mut st.view3d, &mut st.solidcraft.nav, nav_rect, nav_bounds, bounds);
    if st.solidcraft.nav.claimed() {
        ev.clicked = None;
        ev.clicked_sub = None;
        ev.clicked_empty = false;
    }

    if let GeomPickMode::PickFeatureEdges(fid) = st.pick_mode
        && ev.clicked.is_some()
    {
        if let Some(sub) = ev.clicked_sub.filter(|s| s.kind == PickEntityKind::Edge)
            && let Some(feat) = asset.features.iter_mut().find(|f| f.id == fid)
        {
            let edge_ids = match &mut feat.shape {
                GeomOp::Fillet { edge_ids, .. } | GeomOp::Chamfer { edge_ids, .. } => Some(edge_ids),
                _ => None,
            };
            if let Some(ids) = edge_ids {
                if let Some(pos) = ids.iter().position(|&e| e == sub.index) {
                    ids.remove(pos);
                    st.set_status(format!("Removed edge #{} from feature #{fid}", sub.index));
                } else {
                    ids.push(sub.index);
                    ids.sort_unstable();
                    ids.dedup();
                    st.set_status(format!("Added edge #{} to feature #{fid}", sub.index));
                }
                discrete = true;
            }
        } else {
            st.set_status("No edge under cursor");
        }
    } else if st.pick_mode != GeomPickMode::None
        && ev.clicked.is_some()
        && let Some(ref iname) = st.selected_iface
        && let Some(iface) = asset.interfaces.iter_mut().find(|i| &i.name == iname)
    {
        let added = match st.pick_mode {
            GeomPickMode::PickFace => ev
                .clicked_sub
                .filter(|s| s.kind == PickEntityKind::Face)
                .map(|s| GeomSelector::CadFace { feature: 0, face: s.index }),
            GeomPickMode::PickEdge => ev
                .clicked_sub
                .filter(|s| s.kind == PickEntityKind::Edge)
                .map(|s| GeomSelector::CadEdge { feature: 0, edge: s.index }),
            GeomPickMode::PickPoint => ev
                .clicked_sub
                .filter(|s| s.kind == PickEntityKind::Vertex)
                .map(|s| GeomSelector::CadVertex { feature: 0, vertex: s.index })
                .or_else(|| ev.hover_point.map(|point| GeomSelector::Nearest { point })),
            GeomPickMode::TangentChain => ev.hover_point.map(|seed| GeomSelector::Tangent {
                seed,
                angle_deg: st.pick_angle,
            }),
            GeomPickMode::TangentEdge => ev.hover_point.map(|seed| GeomSelector::TangentEdge {
                seed,
                angle_deg: st.pick_angle,
                crease: DEFAULT_CREASE_ANGLE,
            }),
            GeomPickMode::None | GeomPickMode::PickFeatureEdges(_) => None,
        };
        if let Some(sel) = added {
            let unstable = !outcome.used_occt
                && matches!(
                    sel,
                    GeomSelector::CadFace { .. } | GeomSelector::CadEdge { .. } | GeomSelector::CadVertex { .. }
                );
            if !iface.selectors.contains(&sel) {
                iface.selectors.push(sel);
                st.resolved_key = 0;
                if unstable {
                    st.set_status(format!(
                        "Added selector to '{}' (fallback mesh: IDs may shift on edit; prefer Tangent/Plane/Box)",
                        iface.name
                    ));
                } else {
                    st.set_status(format!("Added selector to '{}'", iface.name));
                }
                discrete = true;
            }
        } else {
            st.set_status("No matching entity under cursor");
        }
    }

    discrete
}

fn ensure_mesh_render_cache<'a>(
    st: &'a mut GeomEditorState,
    asset: &GeometryAsset,
    mesh: &Arc<Mesh>,
    mat_tint: Option<Color32>,
) -> &'a MeshRenderCache {
    let color = mat_tint.map(|c| [c.r(), c.g(), c.b()]).unwrap_or([170, 178, 198]);
    let key_matches = st.mesh_render_cache.as_ref().is_some_and(|c| {
        c.mesh_key == st.last_mesh_key
            && c.asset_name == asset.name
            && c.node_edit == st.node_edit
            && c.color == color
    });
    if !key_matches {
        let snap = Snapshot {
            nodes: mesh.nodes.iter().map(|q| [q[0] as f32, q[1] as f32, q[2] as f32]).collect(),
            ..Default::default()
        };
        let visuals = vec![Visual::Mesh {
            comp: ACTIVE_MESH_COMP,
            src: NodeSrc::Global,
            nodes: Arc::new((0..mesh.nodes.len() as i32).collect()),
            tris: Arc::new(mesh.tris.clone()),
            tri_elem: Arc::new(vec![]),
            lines: Arc::new(mesh.lines.clone()),
            color,
            name: asset.name.clone(),
            stress: None,
            scalar: false,
            efield: None,
            line_radius: 0.0,
        }];
        let pick_points = if st.node_edit {
            mesh.nodes
                .iter()
                .enumerate()
                .map(|(ni, &p)| (p, PickSubId::new(PickEntityKind::Node, ni as u32).pack()))
                .collect()
        } else {
            Vec::new()
        };
        let bounds = mesh_bounds(mesh);
        st.mesh_render_cache = Some(MeshRenderCache {
            mesh_key: st.last_mesh_key.clone(),
            asset_name: asset.name.clone(),
            node_edit: st.node_edit,
            color,
            snap,
            visuals,
            pick_points,
            bounds,
        });
    }
    st.mesh_render_cache.as_ref().unwrap()
}

fn ensure_mesh_with_model_cache<'a>(
    st: &'a mut GeomEditorState,
    asset: &GeometryAsset,
    mesh: &Arc<Mesh>,
    mat_tint: Option<Color32>,
    p: &omp::run::Preview,
    preview_rev: u64,
) -> &'a MeshWithModelCache {
    let color = mat_tint.map(|c| [c.r(), c.g(), c.b()]).unwrap_or([170, 178, 198]);
    let key_matches = st.mesh_with_model_cache.as_ref().is_some_and(|c| {
        c.mesh_key == st.last_mesh_key
            && c.asset_name == asset.name
            && c.color == color
            && c.preview_rev == preview_rev
    });
    if !key_matches {
        let mut snap = p.snap.clone();
        let base_node = snap.nodes.len() as i32;
        snap.nodes.extend(mesh.nodes.iter().map(|q| [q[0] as f32, q[1] as f32, q[2] as f32]));
        let mut visuals = p.visuals.clone();
        visuals.push(Visual::Mesh {
            comp: ACTIVE_MESH_COMP,
            src: NodeSrc::Global,
            nodes: Arc::new((base_node..base_node + mesh.nodes.len() as i32).collect()),
            tris: Arc::new(mesh.tris.clone()),
            tri_elem: Arc::new(vec![]),
            lines: Arc::new(mesh.lines.clone()),
            color,
            name: asset.name.clone(),
            stress: None,
            scalar: false,
            efield: None,
            line_radius: 0.0,
        });
        st.mesh_with_model_cache = Some(MeshWithModelCache {
            mesh_key: st.last_mesh_key.clone(),
            asset_name: asset.name.clone(),
            color,
            preview_rev,
            snap,
            visuals,
        });
    }
    st.mesh_with_model_cache.as_ref().unwrap()
}

fn viewport_3d_mesh(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    st: &mut GeomEditorState,
    mesh: &Arc<Mesh>,
    mat_tint: Option<Color32>,
    model_preview: Option<&omp::run::Preview>,
    preview_rev: u64,
) -> bool {
    let mut discrete = false;
    let dark = ui.visuals().dark_mode;
    let mut points = Vec::new();
    let sel_iface = st.selected_iface.clone();
    for (k, r) in st.resolved_ifaces.iter().enumerate() {
        let active = sel_iface.as_deref() == Some(r.name.as_str());
        let col = if active {
            theme::iface_active(dark)
        } else {
            theme::iface_palette(k, dark)
        };
        let rad = if active { 4.2 } else { 2.5 };
        for &ni in &r.nodes {
            if let Some(&p) = mesh.nodes.get(ni as usize) {
                points.push((p, col, rad));
            }
        }
    }

    let box_sel = st.node_edit && st.node_edit_mode == NodeEditMode::BoxSelect;
    let paint_mode = st.node_edit && st.node_edit_mode == NodeEditMode::Brush;
    let hint = if st.node_edit {
        match st.node_edit_mode {
            NodeEditMode::Click => "click a node to add/remove · Esc: exit · drag: orbit · scroll: zoom",
            NodeEditMode::Brush => "left-drag: brush nodes · Esc: exit · right-drag: orbit · scroll: zoom",
            NodeEditMode::BoxSelect => "left-drag rectangle: box-select nodes · Esc: exit · right-drag: orbit",
        }
    } else {
        "drag or middle-drag: orbit · shift+drag: pan · wheel: zoom to cursor · middle double-click: fit"
    };

    let cache_bounds = ensure_mesh_render_cache(st, asset, mesh, mat_tint).bounds;
    let active_preview = st.show_model_preview.then_some(model_preview).flatten();
    let nav_bounds = if active_preview.is_some() {
        union_bounds(cache_bounds, st.preview_bounds)
    } else {
        cache_bounds
    };
    let orbit_center = if active_preview.is_some() {
        if (st.fit_requested || !st.view3d.fitted)
            && let Some((lo, hi)) = nav_bounds
        {
            st.view3d.fit_box(lo, hi);
            st.fit_requested = false;
        }
        None
    } else {
        sync_orbit_center(st, cache_bounds)
    };
    let mut lines3d = Vec::new();
    let mut surfaces = Vec::new();
    if let Some(p) = active_preview {
        append_model_preview_cfd(p, dark, &mut lines3d, &mut surfaces);
        let _ = ensure_mesh_with_model_cache(st, asset, mesh, mat_tint, p, preview_rev);
    }
    let cache = st.mesh_render_cache.as_ref().unwrap();
    let (vis_slice, snap_ref, extra_bounds) = if let Some(p) = active_preview {
        let merged = st.mesh_with_model_cache.as_ref().unwrap();
        (merged.visuals.as_slice(), &merged.snap, p.cfd.bounds)
    } else {
        (cache.visuals.as_slice(), &cache.snap, None)
    };
    let opts = DrawOpts {
        points,
        lines3d,
        surfaces,
        bounds: extra_bounds,
        pick_points: &cache.pick_points,
        paint_mode,
        box_select: box_sel,
        hint: Some(hint.into()),
        orbit_center,
        ..Default::default()
    };
    st.view3d.ext_nav = true;
    let nav_rect = super::geom_nav::viewport_rect(ui);
    super::geom_nav::begin(ui, &mut st.view3d, &mut st.solidcraft.nav, nav_rect, nav_bounds, box_sel || paint_mode);
    let mut ev = st.view3d.show(ui, vis_slice, snap_ref, &opts);
    super::geom_nav::finish(ui, &mut st.view3d, &mut st.solidcraft.nav, nav_rect, nav_bounds, cache_bounds);
    if st.solidcraft.nav.claimed() {
        ev.clicked = None;
        ev.clicked_sub = None;
        ev.clicked_empty = false;
    }

    if st.node_edit
        && let Some(ref iname) = st.selected_iface
    {
        let mut nodes_hit: Vec<u32> = Vec::new();
        let mut stroke_ended = false;
        match st.node_edit_mode {
            NodeEditMode::Click => {
                if ev.clicked.is_some()
                    && let Some(sub) = ev.clicked_sub
                    && sub.kind == PickEntityKind::Node
                {
                    nodes_hit.push(sub.index);
                    discrete = true;
                }
            }
            NodeEditMode::Brush => {
                if ev.dragging_primary {
                    if let Some(w) = ev.hover_point {
                        let far = st
                            .last_brush_pt
                            .is_none_or(|l| omp::fe::geom::dist(l, w) > st.brush_radius * 0.35);
                        if far {
                            for (ni, &p) in mesh.nodes.iter().enumerate() {
                                if omp::fe::geom::dist(p, w) <= st.brush_radius {
                                    nodes_hit.push(ni as u32);
                                }
                            }
                            st.last_brush_pt = Some(w);
                        }
                    }
                } else {
                    if st.last_brush_pt.is_some() || st.brush_dirty {
                        stroke_ended = true;
                    }
                    st.last_brush_pt = None;
                }
            }
            NodeEditMode::BoxSelect => {
                if !ev.box_selected_ids.is_empty() {
                    for raw in ev.box_selected_ids {
                        if let Some(sub) = PickSubId::unpack(raw)
                            && sub.kind == PickEntityKind::Node
                        {
                            nodes_hit.push(sub.index);
                        }
                    }
                    discrete = true;
                }
            }
        }
        if !nodes_hit.is_empty() {
            apply_node_edits(asset, mesh, iname, &nodes_hit, st.node_polarity);
            if st.node_edit_mode == NodeEditMode::Brush {
                patch_resolved_iface(&mut st.resolved_ifaces, iname, &nodes_hit, st.node_polarity);
                st.brush_dirty = true;
            } else {
                st.resolved_key = 0;
            }
        }
        if stroke_ended && st.brush_dirty {
            st.brush_dirty = false;
            st.resolved_key = 0;
            discrete = true;
        }
    }

    discrete
}

// ============================================================================
// Embedded 2D orthographic sketch / mesh canvas (reusing geom2d_editor helpers)
// ============================================================================

fn viewport_2d(
    ui: &mut egui::Ui,
    asset: &mut GeometryAsset,
    st: &mut GeomEditorState,
    env: &ParamEnv,
    eval_res: &Option<Result<Arc<EvalOutcome>, String>>,
    mesh_res: &Option<Result<Arc<Mesh>, String>>,
) -> bool {
    let mut discrete = false;
    let dark = ui.visuals().dark_mode;

    viewport_2d_toolbar(ui, st);

    let eval_err = eval_res.as_ref().and_then(|r| r.as_ref().err());
    if let Some(err) = eval_err {
        ui.horizontal_wrapped(|ui| {
            icons::show(ui, ic::ERROR, 14.0, theme::error(dark));
            ui.label(
                RichText::new(if st.last_good_eval.is_some() {
                    format!("Geometry error (showing last valid preview): {err}")
                } else {
                    format!("Geometry error: {err}")
                })
                .small()
                .color(theme::error(dark)),
            );
        });
    }

    let outcome_opt = eval_res
        .as_ref()
        .and_then(|r| r.as_ref().ok())
        .or(st.last_good_eval.as_ref())
        .cloned();

    let avail = ui.available_size().max(vec2(200.0, 200.0));
    let (resp, painter) = ui.allocate_painter(avail, Sense::click_and_drag());
    let rect = resp.rect;
    let vis = ui.visuals().clone();
    painter.rect_filled(rect, 0.0, vis.extreme_bg_color);
    let painter = painter.with_clip_rect(rect);

    if !st.view2d.fitted
        && let Some(ref out) = outcome_opt
    {
        if let Some(ref g2) = out.geom2d {
            let (lo, hi) = g2.bounds();
            fit_bounds(&mut st.view2d, lo, hi, rect);
        } else {
            fit_bounds(&mut st.view2d, [-0.5, -0.5], [0.5, 0.5], rect);
        }
        st.view2d.fitted = true;
    }

    // Zoom around cursor
    if let Some(hp) = resp.hover_pos() {
        let (scroll, zoom) = ui.input(|i| (i.smooth_scroll_delta.y, i.zoom_delta()));
        let f = ((scroll * 0.002) as f64).exp() * zoom as f64;
        if (f - 1.0).abs() > 1e-9 {
            let cw = s2w(rect, st.view2d.vc, st.view2d.scale, hp);
            st.view2d.scale = (st.view2d.scale * f).clamp(1e-6, 1e9);
            st.view2d.vc = [
                cw[0] - (hp.x - rect.center().x) as f64 / st.view2d.scale,
                cw[1] + (hp.y - rect.center().y) as f64 / st.view2d.scale,
            ];
        }
    }
    let (vc, sc) = (st.view2d.vc, st.view2d.scale);
    draw_grid_axes(&painter, rect, vc, sc, &vis);

    let accent = vis.hyperlink_color;
    let ink = vis.strong_text_color();
    let tol = 0.5 / sc;
    let rot_m = omp::fe::geom::rot_matrix(asset.plane.rot);
    let origin = asset.plane.origin;
    let to_local2 = |p3: [f64; 3]| -> P {
        let v = omp::fe::geom::mat_t_vec(rot_m, omp::fe::geom::sub(p3, origin));
        [v[0], v[1]]
    };

    if st.step == GeomStep::Meshing
        && let Some(Ok(mesh)) = mesh_res
    {
        viewport_2d_mesh_overlay(&painter, rect, asset, st, mesh, vc, sc, accent, dark);
        discrete |= viewport_2d_node_edit(ui, &painter, &resp, rect, asset, st, mesh, vc, sc);
    }

    // Draw cached evaluated 2D outlines (closed in ink, open profiles in amber)
    let zb = (sc.log2() * 2.0).round() as i32;
    if let Some(ref out) = outcome_opt
        && let Some(ref g2) = out.geom2d
    {
        if st.outlines_2d_key != (st.eval_key, zb) {
            st.outlines_2d = g2.outlines_tagged(tol);
            st.outlines_2d_key = (st.eval_key, zb);
        }
        let open_col = theme::geom_open_curve(dark);
        for (pts, closed) in &st.outlines_2d {
            let q: Vec<Pos2> = pts.iter().map(|&p| w2s(rect, vc, sc, p)).collect();
            if *closed {
                painter.add(egui::Shape::closed_line(q, Stroke::new(1.8, ink)));
            } else {
                painter.add(egui::Shape::line(q, Stroke::new(2.0, open_col)));
            }
        }
    }

    // Step 1 selector gizmos in 2D
    if st.step == GeomStep::Setup
        && let Some(ref iname) = st.selected_iface
        && let Some(iface) = asset.interfaces.iter().find(|i| &i.name == iname)
    {
        paint_2d_selector_gizmos(
            &painter,
            rect,
            vc,
            sc,
            &iface.selectors,
            &st.outlines_2d,
            &to_local2,
            &rot_m,
            dark,
        );
    }

    // Selected feature outline & draggable handles (Step 1)
    let sel_feat_idx = if st.step == GeomStep::Setup {
        st.selected_feature.filter(|&i| i < asset.features.len())
    } else {
        None
    };
    let mut handles: Vec<P> = Vec::new();
    let mut locked_handles: Vec<bool> = Vec::new();
    if let Some(fi) = sel_feat_idx
        && let Some(g2s) = geom_op_to_g2shape(&asset.features[fi].shape, env)
    {
        for (pts, closed) in g2s.sample(tol) {
            let q: Vec<Pos2> = pts.iter().map(|&p| w2s(rect, vc, sc, p)).collect();
            if closed {
                painter.add(egui::Shape::closed_line(q, Stroke::new(2.2, accent)));
            } else {
                painter.add(egui::Shape::line(q, Stroke::new(2.2, accent)));
            }
        }
        if let G2Shape::Sketch { start, segs, .. } = &g2s {
            draw_sketch_guides(&painter, rect, vc, sc, *start, segs, accent);
        }
        handles = g2s.handles();
        locked_handles = (0..handles.len())
            .map(|k| handle_is_fully_expr(&asset.features[fi].shape, k))
            .collect();
        for (k, &p) in handles.iter().enumerate() {
            let q = w2s(rect, vc, sc, p);
            let fully_locked = locked_handles.get(k).copied().unwrap_or(false);
            let partial_expr = !fully_locked && handle_has_any_expr(&asset.features[fi].shape, k);
            let on = st.view2d.drag == Some(k);
            if fully_locked {
                let r = Rect::from_center_size(q, vec2(7.0, 7.0));
                painter.rect_filled(r, 1.0, vis.widgets.noninteractive.bg_fill);
                painter.rect_stroke(r, 1.0, Stroke::new(1.2, vis.weak_text_color()), egui::StrokeKind::Inside);
            } else {
                let fill = if on {
                    Color32::WHITE
                } else if partial_expr {
                    accent.gamma_multiply(0.55)
                } else {
                    accent
                };
                painter.circle_filled(q, if on { 6.0 } else { 4.5 }, fill);
                painter.circle_stroke(q, if on { 6.0 } else { 4.5 }, Stroke::new(1.0, vis.extreme_bg_color));
            }
        }
    }

    discrete |= viewport_2d_interaction(
        ui,
        &resp,
        rect,
        asset,
        st,
        env,
        sel_feat_idx,
        &handles,
        &locked_handles,
    );

    if resp.double_clicked() {
        st.view2d.fitted = false;
    }
    let scrim = theme::scrim_fill(dark);
    let scrim_stroke = Stroke::new(1.0, theme::popover_stroke(dark));
    let pad = vec2(6.0, 3.0);
    if let Some(hp) = resp.hover_pos() {
        let alt = ui.input(|i| i.modifiers.alt);
        let snap_on = st.view2d.snap_on != alt;
        let w = snap_pt(s2w(rect, st.view2d.vc, st.view2d.scale, hp), snap_on, st.view2d.snap);
        let col = vis.weak_text_color();
        let g = painter.layout_no_wrap(format!("u {:.5}  v {:.5}  [m]", w[0], w[1]), FontId::monospace(theme::FONT_MIN), col);
        let sz = g.size() + pad * 2.0;
        let pill = Rect::from_min_size(pos2(rect.right() - 8.0 - sz.x, rect.top() + 8.0), sz);
        painter.rect_filled(pill, CornerRadius::same(theme::R_SM), scrim);
        painter.rect_stroke(pill, CornerRadius::same(theme::R_SM), scrim_stroke, StrokeKind::Inside);
        painter.galley(pill.min + pad, g, col);
    }
    // Offset 2D hint above X-axis tick labels (`bottom - 24.0`) with a translucent scrim pill
    if rect.width() > 220.0 {
        let col = vis.weak_text_color();
        let g = painter.layout(
            "wheel: zoom · drag background: pan · drag handles: edit · alt: toggle snap · double-click: fit".into(),
            FontId::proportional(theme::FONT_MIN),
            col,
            (rect.width() - 28.0).max(120.0),
        );
        let sz = g.size() + pad * 2.0;
        let pill = Rect::from_min_size(pos2(rect.left() + 8.0, rect.bottom() - 24.0 - sz.y), sz);
        painter.rect_filled(pill, CornerRadius::same(theme::R_SM), scrim);
        painter.rect_stroke(pill, CornerRadius::same(theme::R_SM), scrim_stroke, StrokeKind::Inside);
        painter.galley(pill.min + pad, g, col);
    }

    discrete
}

fn viewport_2d_toolbar(ui: &mut egui::Ui, st: &mut GeomEditorState) {
    ui.horizontal_wrapped(|ui| {
        if ui
            .add(icons::button(ic::FIT, "Fit"))
            .on_hover_text("Fit 2D geometry in the canvas")
            .clicked()
        {
            st.view2d.fitted = false;
        }
        ui.checkbox(&mut st.view2d.snap_on, "Snap");
        ui.add_enabled_ui(st.view2d.snap_on, |ui| {
            super::numfield::bounded_drag(ui, &mut st.view2d.snap, 1e-9, 1e6, |dv| dv.speed(0.001).suffix(" m").max_decimals(5));
        });
        if st.step == GeomStep::Setup {
            ui.checkbox(&mut st.view2d.add_points, "Click adds points")
                .on_hover_text("With a 2D Polygon, Polyline, or Sketch selected, clicking adds a vertex");
            if st.pick_mode != GeomPickMode::None && ui.small_button("Done picking (Esc)").clicked() {
                st.pick_mode = GeomPickMode::None;
            }
        }
        if st.fit_requested {
            st.view2d.fitted = false;
            st.fit_requested = false;
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn viewport_2d_mesh_overlay(
    painter: &egui::Painter,
    rect: Rect,
    asset: &GeometryAsset,
    st: &mut GeomEditorState,
    mesh: &Arc<Mesh>,
    vc: P,
    sc: f64,
    accent: Color32,
    dark: bool,
) {
    let mut ph = std::collections::hash_map::DefaultHasher::new();
    for x in asset.plane.origin.iter().chain(&asset.plane.rot) {
        x.to_bits().hash(&mut ph);
    }
    let plane_hash = ph.finish();
    let cache_ok = st
        .mesh_2d_cache
        .as_ref()
        .is_some_and(|c| c.mesh_key == st.last_mesh_key && c.plane_hash == plane_hash);

    if !cache_ok {
        let rot_m = omp::fe::geom::rot_matrix(asset.plane.rot);
        let to_local2 = |p3: [f64; 3]| -> P {
            let v = omp::fe::geom::mat_t_vec(rot_m, omp::fe::geom::sub(p3, asset.plane.origin));
            [v[0], v[1]]
        };
        let mut polys = Vec::with_capacity(mesh.elems.len());
        let mut edge_set: HashSet<(u32, u32)> = HashSet::new();
        let mut lines = Vec::new();
        for e in &mesh.elems {
            let nc = mesh.shape.n_corners().min(e.len());
            if nc >= 3 {
                let poly: Vec<P> = e[..nc]
                    .iter()
                    .filter_map(|&ni| mesh.nodes.get(ni as usize).map(|&p| to_local2(p)))
                    .collect();
                if poly.len() >= 3 {
                    polys.push(poly);
                }
                for k in 0..nc {
                    let (a, b) = (e[k], e[(k + 1) % nc]);
                    if edge_set.insert((a.min(b), a.max(b)))
                        && let (Some(&pa), Some(&pb)) = (mesh.nodes.get(a as usize), mesh.nodes.get(b as usize))
                    {
                        lines.push([to_local2(pa), to_local2(pb)]);
                    }
                }
            }
        }
        st.mesh_2d_cache = Some(Mesh2DCache {
            mesh_key: st.last_mesh_key.clone(),
            plane_hash,
            polys,
            lines,
        });
    }

    let cache = st.mesh_2d_cache.as_ref().unwrap();
    let fill = accent.gamma_multiply(0.10);
    let line = Stroke::new(0.8, accent.gamma_multiply(0.6));
    let mut scratch = Vec::with_capacity(8);
    for poly in &cache.polys {
        scratch.clear();
        for &p in poly {
            scratch.push(w2s(rect, vc, sc, p));
        }
        painter.add(egui::Shape::convex_polygon(scratch.clone(), fill, Stroke::NONE));
    }
    for [a, b] in &cache.lines {
        painter.line_segment([w2s(rect, vc, sc, *a), w2s(rect, vc, sc, *b)], line);
    }

    let rot_m = omp::fe::geom::rot_matrix(asset.plane.rot);
    let to_local2 = |p3: [f64; 3]| -> P {
        let v = omp::fe::geom::mat_t_vec(rot_m, omp::fe::geom::sub(p3, asset.plane.origin));
        [v[0], v[1]]
    };
    let sel_name = st.selected_iface.as_deref();
    for (k, r) in st.resolved_ifaces.iter().enumerate() {
        let active = sel_name == Some(r.name.as_str());
        let col = if active {
            theme::iface_active(dark)
        } else {
            theme::iface_palette(k, dark)
        };
        let rad = if active { 4.5 } else { 3.0 };
        for &ni in &r.nodes {
            if let Some(&p) = mesh.nodes.get(ni as usize) {
                painter.circle_filled(w2s(rect, vc, sc, to_local2(p)), rad, col);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn viewport_2d_node_edit(
    ui: &egui::Ui,
    painter: &egui::Painter,
    resp: &egui::Response,
    rect: Rect,
    asset: &mut GeometryAsset,
    st: &mut GeomEditorState,
    mesh: &Arc<Mesh>,
    vc: P,
    sc: f64,
) -> bool {
    let mut discrete = false;
    if !st.node_edit {
        return false;
    }
    let Some(ref iname) = st.selected_iface.clone() else {
        return false;
    };
    let rot_m = omp::fe::geom::rot_matrix(asset.plane.rot);
    let to_local2 = |p3: [f64; 3]| -> P {
        let v = omp::fe::geom::mat_t_vec(rot_m, omp::fe::geom::sub(p3, asset.plane.origin));
        [v[0], v[1]]
    };

    if st.node_edit_mode == NodeEditMode::BoxSelect {
        if resp.drag_started_by(egui::PointerButton::Primary) {
            st.last_brush_pt = resp.interact_pointer_pos().map(|p| [p.x as f64, p.y as f64, 0.0]);
        }
        if let Some(a_pt) = st.last_brush_pt {
            let a = pos2(a_pt[0] as f32, a_pt[1] as f32);
            let b = resp.interact_pointer_pos().or(resp.hover_pos()).unwrap_or(a);
            let r = Rect::from_two_pos(a, b);
            if resp.drag_stopped_by(egui::PointerButton::Primary) || !ui.input(|i| i.pointer.primary_down()) {
                st.last_brush_pt = None;
                if r.width() > 3.0 || r.height() > 3.0 {
                    let hits: Vec<u32> = mesh
                        .nodes
                        .iter()
                        .enumerate()
                        .filter(|(_, p)| r.contains(w2s(rect, vc, sc, to_local2(**p))))
                        .map(|(ni, _)| ni as u32)
                        .collect();
                    if !hits.is_empty() {
                        apply_node_edits(asset, mesh, iname, &hits, st.node_polarity);
                        st.resolved_key = 0;
                        discrete = true;
                    }
                }
            } else {
                let dark = ui.visuals().dark_mode;
                painter.rect_filled(r, 0.0, theme::sel_box_fill_for(dark));
                painter.rect_stroke(r, 0.0, Stroke::new(1.5, theme::sel_box_stroke_for(dark)), egui::StrokeKind::Inside);
            }
        }
    } else if st.node_edit_mode == NodeEditMode::Brush {
        if resp.dragged_by(egui::PointerButton::Primary)
            && let Some(pp) = resp.interact_pointer_pos()
        {
            let w2 = s2w(rect, vc, sc, pp);
            let w3 = asset.plane.to_world(w2);
            let far = st
                .last_brush_pt
                .is_none_or(|l| omp::fe::geom::dist(l, w3) > st.brush_radius * 0.35);
            if far {
                let hits: Vec<u32> = mesh
                    .nodes
                    .iter()
                    .enumerate()
                    .filter(|(_, p)| omp::fe::geom::dist(**p, w3) <= st.brush_radius)
                    .map(|(ni, _)| ni as u32)
                    .collect();
                if !hits.is_empty() {
                    apply_node_edits(asset, mesh, iname, &hits, st.node_polarity);
                    patch_resolved_iface(&mut st.resolved_ifaces, iname, &hits, st.node_polarity);
                    st.brush_dirty = true;
                }
                st.last_brush_pt = Some(w3);
            }
        } else {
            if st.brush_dirty {
                st.brush_dirty = false;
                st.resolved_key = 0;
                discrete = true;
            }
            st.last_brush_pt = None;
        }
    } else if resp.clicked_by(egui::PointerButton::Primary)
        && let Some(pp) = resp.interact_pointer_pos()
    {
        let mut best: Option<(u32, f32)> = None;
        for (ni, &p) in mesh.nodes.iter().enumerate() {
            let d = w2s(rect, vc, sc, to_local2(p)).distance(pp);
            if d < 12.0 && best.is_none_or(|(_, bd)| d < bd) {
                best = Some((ni as u32, d));
            }
        }
        if let Some((ni, _)) = best {
            apply_node_edits(asset, mesh, iname, &[ni], st.node_polarity);
            st.resolved_key = 0;
            discrete = true;
        }
    }
    discrete
}

#[allow(clippy::too_many_arguments)]
fn paint_2d_selector_gizmos(
    painter: &egui::Painter,
    rect: Rect,
    vc: P,
    sc: f64,
    selectors: &[GeomSelector],
    outlines: &[(Vec<P>, bool)],
    to_local2: &dyn Fn([f64; 3]) -> P,
    rot_m: &[[f64; 3]; 3],
    dark: bool,
) {
    let active_col = theme::iface_active(dark);
    for sel in selectors {
        match sel {
            GeomSelector::All => {
                for (pts, closed) in outlines {
                    let q: Vec<Pos2> = pts.iter().map(|&p| w2s(rect, vc, sc, p)).collect();
                    if *closed {
                        painter.add(egui::Shape::closed_line(q, Stroke::new(2.5, active_col)));
                    } else {
                        painter.add(egui::Shape::line(q, Stroke::new(2.5, active_col)));
                    }
                }
            }
            GeomSelector::Box { min, max } => {
                let mut lo = [f64::INFINITY; 2];
                let mut hi = [f64::NEG_INFINITY; 2];
                for sx in [min[0], max[0]] {
                    for sy in [min[1], max[1]] {
                        for sz in [min[2], max[2]] {
                            let p2 = to_local2([sx, sy, sz]);
                            lo[0] = lo[0].min(p2[0]);
                            lo[1] = lo[1].min(p2[1]);
                            hi[0] = hi[0].max(p2[0]);
                            hi[1] = hi[1].max(p2[1]);
                        }
                    }
                }
                let p0 = w2s(rect, vc, sc, lo);
                let p1 = w2s(rect, vc, sc, hi);
                let r = Rect::from_two_pos(p0, p1);
                painter.rect_stroke(r, 0.0, Stroke::new(1.6, theme::gizmo_box(dark)), egui::StrokeKind::Inside);
            }
            GeomSelector::Sphere { center, radius } => {
                let c = w2s(rect, vc, sc, to_local2(*center));
                let r_px = (radius.abs() * sc) as f32;
                painter.circle_stroke(c, r_px.max(2.0), Stroke::new(1.6, theme::gizmo_sphere(dark)));
                painter.circle_filled(c, 3.5, theme::gizmo_sphere(dark));
            }
            GeomSelector::Plane { point, normal, .. } => {
                let col = theme::gizmo_plane(dark);
                let p2 = to_local2(*point);
                let n3 = omp::fe::geom::mat_t_vec(*rot_m, *normal);
                let nlen = (n3[0] * n3[0] + n3[1] * n3[1]).sqrt();
                let c = w2s(rect, vc, sc, p2);
                painter.circle_filled(c, 4.0, col);
                if nlen > 1e-6 {
                    let nx = n3[0] / nlen;
                    let ny = n3[1] / nlen;
                    let tx = -ny;
                    let ty = nx;
                    let span = (rect.width().max(rect.height()) as f64) / sc;
                    let a = w2s(rect, vc, sc, [p2[0] - tx * span, p2[1] - ty * span]);
                    let b = w2s(rect, vc, sc, [p2[0] + tx * span, p2[1] + ty * span]);
                    painter.line_segment([a, b], Stroke::new(1.5, col));
                    let tip = w2s(rect, vc, sc, [p2[0] + nx * 24.0 / sc, p2[1] + ny * 24.0 / sc]);
                    painter.line_segment([c, tip], Stroke::new(1.5, col));
                }
            }
            GeomSelector::Nearest { point } | GeomSelector::Tangent { seed: point, .. } => {
                let c = w2s(rect, vc, sc, to_local2(*point));
                painter.circle_stroke(c, 7.0, Stroke::new(1.8, active_col));
                painter.circle_filled(c, 3.5, active_col);
            }
            GeomSelector::TangentEdge { seed, .. } => {
                let s2 = to_local2(*seed);
                let c = w2s(rect, vc, sc, s2);
                painter.circle_stroke(c, 7.0, Stroke::new(1.8, active_col));
                painter.circle_filled(c, 3.5, active_col);
                // Highlight closest segment in outlines
                let mut best: Option<(P, P, f64)> = None;
                for (pts, closed) in outlines {
                    if pts.len() < 2 {
                        continue;
                    }
                    let n = if *closed { pts.len() } else { pts.len() - 1 };
                    for k in 0..n {
                        let a = pts[k];
                        let b = pts[(k + 1) % pts.len()];
                        let mid = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
                        let d = ((mid[0] - s2[0]).powi(2) + (mid[1] - s2[1]).powi(2)).sqrt();
                        if best.is_none_or(|(_, _, bd)| d < bd) {
                            best = Some((a, b, d));
                        }
                    }
                }
                if let Some((a, b, _)) = best {
                    painter.line_segment([w2s(rect, vc, sc, a), w2s(rect, vc, sc, b)], Stroke::new(3.0, active_col));
                }
            }
            GeomSelector::Paint { pts, .. } => {
                for &p in pts {
                    painter.circle_filled(w2s(rect, vc, sc, to_local2(p)), 4.0, active_col);
                }
            }
            _ => {}
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn viewport_2d_interaction(
    ui: &egui::Ui,
    resp: &egui::Response,
    rect: Rect,
    asset: &mut GeometryAsset,
    st: &mut GeomEditorState,
    env: &ParamEnv,
    sel_feat_idx: Option<usize>,
    handles: &[P],
    locked_handles: &[bool],
) -> bool {
    let mut discrete = false;
    let alt = ui.input(|i| i.modifiers.alt);
    let snap_on = st.view2d.snap_on != alt;
    let picking_2d = st.step == GeomStep::Setup && st.pick_mode != GeomPickMode::None;
    let (vc, sc) = (st.view2d.vc, st.view2d.scale);

    if resp.drag_started_by(egui::PointerButton::Primary) && !picking_2d && !st.node_edit {
        st.view2d.drag = None;
        if let Some(pp) = resp.interact_pointer_pos() {
            let mut best: Option<(usize, f32)> = None;
            for (k, &p) in handles.iter().enumerate() {
                if locked_handles.get(k).copied().unwrap_or(false) {
                    continue;
                }
                let d = w2s(rect, vc, sc, p).distance(pp);
                if d < 10.0 && best.is_none_or(|(_, bd)| d < bd) {
                    best = Some((k, d));
                }
            }
            st.view2d.drag = best.map(|b| b.0);
        }
    }
    if resp.dragged_by(egui::PointerButton::Primary) && !st.node_edit {
        match (st.view2d.drag, sel_feat_idx, resp.interact_pointer_pos()) {
            (Some(k), Some(fi), Some(pp)) => {
                let p = snap_pt(s2w(rect, vc, sc, pp), snap_on, st.view2d.snap);
                apply_2d_handle(&mut asset.features[fi].shape, env, k, p);
            }
            _ if !picking_2d => {
                let d = resp.drag_delta();
                st.view2d.vc = [vc[0] - d.x as f64 / sc, vc[1] + d.y as f64 / sc];
            }
            _ => {}
        }
    } else if resp.dragged_by(egui::PointerButton::Middle) || resp.dragged_by(egui::PointerButton::Secondary) {
        let d = resp.drag_delta();
        st.view2d.vc = [vc[0] - d.x as f64 / sc, vc[1] + d.y as f64 / sc];
    }
    if resp.drag_stopped() {
        st.view2d.drag = None;
    }

    // Click to pick in 2D Setup (with deduplication) or append points
    if resp.clicked_by(egui::PointerButton::Primary)
        && let Some(pp) = resp.interact_pointer_pos()
    {
        if picking_2d
            && let Some(ref iname) = st.selected_iface
            && let Some(iface) = asset.interfaces.iter_mut().find(|i| &i.name == iname)
        {
            let w2 = s2w(rect, vc, sc, pp);
            let w3 = asset.plane.to_world(w2);
            let sel = match st.pick_mode {
                GeomPickMode::PickPoint => Some(GeomSelector::Nearest { point: w3 }),
                GeomPickMode::PickEdge => Some(GeomSelector::TangentEdge {
                    seed: w3,
                    angle_deg: st.pick_angle,
                    crease: DEFAULT_CREASE_ANGLE,
                }),
                _ => None,
            };
            if let Some(s) = sel {
                let dup = iface.selectors.contains(&s)
                    || iface.selectors.iter().any(|existing| match (existing, &s) {
                        (GeomSelector::Nearest { point: a }, GeomSelector::Nearest { point: b }) => {
                            omp::fe::geom::dist(*a, *b) < 1e-9
                        }
                        (
                            GeomSelector::TangentEdge { seed: a, angle_deg: aa, .. },
                            GeomSelector::TangentEdge { seed: b, angle_deg: ab, .. },
                        ) => omp::fe::geom::dist(*a, *b) < 1e-9 && (aa - ab).abs() < 1e-9,
                        _ => false,
                    });
                if !dup {
                    iface.selectors.push(s);
                    st.resolved_key = 0;
                    st.set_status(format!("Added 2D selector to '{}'", iface.name));
                    discrete = true;
                }
            }
        } else if st.step == GeomStep::Setup
            && st.view2d.add_points
            && let Some(fi) = sel_feat_idx
        {
            let p = snap_pt(s2w(rect, vc, sc, pp), snap_on, st.view2d.snap);
            match &mut asset.features[fi].shape {
                GeomOp::Polygon { pts } => {
                    pts.push(v2_num(p));
                    discrete = true;
                }
                GeomOp::Polyline { pts, .. } => {
                    pts.push(v3_num([p[0], p[1], 0.0]));
                    discrete = true;
                }
                GeomOp::Sketch { segs, .. } => {
                    segs.push(Seg::Line { to: p });
                    discrete = true;
                }
                _ => {}
            }
        }
    }

    discrete
}

// ============================================================================
// Helpers: node overrides, caching, 2D shape handle mapping, GeomOp/Selector UI
// ============================================================================

fn apply_node_edits(
    asset: &mut GeometryAsset,
    mesh: &Mesh,
    iface_name: &str,
    nodes_hit: &[u32],
    polarity_add: bool,
) {
    let cur = asset
        .node_overrides
        .iter()
        .find(|o| o.interface_name == iface_name)
        .cloned()
        .unwrap_or_else(|| omp::geom::NodeOverride {
            interface_name: iface_name.to_string(),
            ..Default::default()
        });
    let mut add_set: HashSet<u32> = cur.add_nodes.into_iter().collect();
    let mut rem_set: HashSet<u32> = cur.remove_nodes.into_iter().collect();
    for &n in nodes_hit {
        if polarity_add {
            rem_set.remove(&n);
            add_set.insert(n);
        } else {
            add_set.remove(&n);
            rem_set.insert(n);
        }
    }
    let mut add_vec: Vec<u32> = add_set.into_iter().collect();
    let mut rem_vec: Vec<u32> = rem_set.into_iter().collect();
    add_vec.sort_unstable();
    rem_vec.sort_unstable();
    let ov = record_node_override(mesh, iface_name, add_vec, rem_vec);
    if let Some(slot) = asset.node_overrides.iter_mut().find(|o| o.interface_name == iface_name) {
        *slot = ov;
    } else {
        asset.node_overrides.push(ov);
    }
}

fn patch_resolved_iface(
    resolved: &mut [ResolvedInterface],
    iface_name: &str,
    nodes_hit: &[u32],
    polarity_add: bool,
) {
    let Some(r) = resolved.iter_mut().find(|r| r.name == iface_name) else {
        return;
    };
    let mut set: HashSet<u32> = r.nodes.iter().copied().collect();
    for &n in nodes_hit {
        if polarity_add {
            set.insert(n);
        } else {
            set.remove(&n);
        }
    }
    r.nodes = set.into_iter().collect();
    r.nodes.sort_unstable();
}

fn hash_param_num(p: &ParamNum, h: &mut impl Hasher) {
    match p {
        ParamNum::Num(v) => {
            0u8.hash(h);
            v.to_bits().hash(h);
        }
        ParamNum::Expr(s) => {
            1u8.hash(h);
            s.hash(h);
        }
    }
}

fn hash_import_source(src: &ImportSource, h: &mut impl Hasher) {
    src.path.hash(h);
    src.sha256.hash(h);
    src.embedded_b64.as_ref().map(|s| s.len()).hash(h);
    src.scale.to_bits().hash(h);
    for v in src.offset {
        v.to_bits().hash(h);
    }
    src.crease.to_bits().hash(h);
}

fn hash_geom_op(op: &GeomOp, h: &mut impl Hasher) {
    std::mem::discriminant(op).hash(h);
    match op {
        GeomOp::Line { a, b } => {
            for p in a.iter().chain(b) {
                hash_param_num(p, h);
            }
        }
        GeomOp::Arc { center, start, axis, angle_deg } => {
            for p in center.iter().chain(start).chain(axis) {
                hash_param_num(p, h);
            }
            hash_param_num(angle_deg, h);
        }
        GeomOp::Polyline { pts, closed } => {
            closed.hash(h);
            pts.len().hash(h);
            for pt in pts {
                for p in pt {
                    hash_param_num(p, h);
                }
            }
        }
        GeomOp::Helix { center, axis, radius, pitch, turns } => {
            for p in center.iter().chain(axis) {
                hash_param_num(p, h);
            }
            hash_param_num(radius, h);
            hash_param_num(pitch, h);
            hash_param_num(turns, h);
        }
        GeomOp::Spline { ctrl, closed, samples } => {
            closed.hash(h);
            samples.hash(h);
            ctrl.len().hash(h);
            for pt in ctrl {
                for p in pt {
                    hash_param_num(p, h);
                }
            }
        }
        GeomOp::PointsCsv { src }
        | GeomOp::ShellMeshImport { src }
        | GeomOp::SurfaceImport { src }
        | GeomOp::VolumeImport { src } => hash_import_source(src, h),
        GeomOp::Rect { center, size, angle_deg } => {
            for p in center.iter().chain(size) {
                hash_param_num(p, h);
            }
            hash_param_num(angle_deg, h);
        }
        GeomOp::Circle { center, radius } => {
            for p in center {
                hash_param_num(p, h);
            }
            hash_param_num(radius, h);
        }
        GeomOp::Ellipse { center, semi, angle_deg } => {
            for p in center.iter().chain(semi) {
                hash_param_num(p, h);
            }
            hash_param_num(angle_deg, h);
        }
        GeomOp::Polygon { pts } => {
            pts.len().hash(h);
            for pt in pts {
                for p in pt {
                    hash_param_num(p, h);
                }
            }
        }
        GeomOp::RegularPolygon { center, radius, sides, angle_deg } => {
            for p in center {
                hash_param_num(p, h);
            }
            hash_param_num(radius, h);
            sides.hash(h);
            hash_param_num(angle_deg, h);
        }
        GeomOp::AirfoilNaca { code, chord, origin, angle_deg, n_pts } => {
            code.hash(h);
            hash_param_num(chord, h);
            for p in origin {
                hash_param_num(p, h);
            }
            hash_param_num(angle_deg, h);
            n_pts.hash(h);
        }
        GeomOp::Sketch { start, segs, closed } => {
            for p in start {
                hash_param_num(p, h);
            }
            closed.hash(h);
            serde_json::to_string(segs).unwrap_or_default().hash(h);
        }
        GeomOp::Box { center, size, rot_deg } => {
            for p in center.iter().chain(size).chain(rot_deg) {
                hash_param_num(p, h);
            }
        }
        GeomOp::Sphere { center, radius } => {
            for p in center {
                hash_param_num(p, h);
            }
            hash_param_num(radius, h);
        }
        GeomOp::Cylinder { a, b, radius } => {
            for p in a.iter().chain(b) {
                hash_param_num(p, h);
            }
            hash_param_num(radius, h);
        }
        GeomOp::Cone { a, b, ra, rb } => {
            for p in a.iter().chain(b) {
                hash_param_num(p, h);
            }
            hash_param_num(ra, h);
            hash_param_num(rb, h);
        }
        GeomOp::Torus { center, axis, major, minor } => {
            for p in center.iter().chain(axis) {
                hash_param_num(p, h);
            }
            hash_param_num(major, h);
            hash_param_num(minor, h);
        }
        GeomOp::Ellipsoid { center, semi } => {
            for p in center.iter().chain(semi) {
                hash_param_num(p, h);
            }
        }
        GeomOp::Extrude2D { profile, origin, rot_deg, dir } => {
            hash_extrude_target(profile, h);
            for p in origin.iter().chain(rot_deg).chain(dir) {
                hash_param_num(p, h);
            }
        }
        GeomOp::Revolve2D { profile, origin, rot_deg, axis_origin, axis_dir, angle_deg } => {
            hash_extrude_target(profile, h);
            for p in origin.iter().chain(rot_deg).chain(axis_origin).chain(axis_dir) {
                hash_param_num(p, h);
            }
            hash_param_num(angle_deg, h);
        }
        GeomOp::Transform { translate, rot_deg, scale } => {
            for p in translate.iter().chain(rot_deg) {
                hash_param_num(p, h);
            }
            hash_param_num(scale, h);
        }
        GeomOp::Fillet { edge_ids, radius } => {
            edge_ids.hash(h);
            hash_param_num(radius, h);
        }
        GeomOp::Chamfer { edge_ids, dist } => {
            edge_ids.hash(h);
            hash_param_num(dist, h);
        }
        GeomOp::CompoundPartition { targets } => targets.hash(h),
        GeomOp::Unknown => {}
    }
}

fn hash_extrude_target(t: &ExtrudeTarget, h: &mut impl Hasher) {
    match t {
        ExtrudeTarget::Inline { features } => {
            0u8.hash(h);
            features.len().hash(h);
            for f in features {
                hash_feature(f, h);
            }
        }
        ExtrudeTarget::Profile { asset_id, profile } => {
            1u8.hash(h);
            asset_id.hash(h);
            profile.hash(h);
        }
    }
}

fn hash_feature(f: &GeomFeature, h: &mut impl Hasher) {
    f.id.hash(h);
    f.name.hash(h);
    f.enabled.hash(h);
    f.op.hash(h);
    f.region.hash(h);
    hash_geom_op(&f.shape, h);
}

fn hash_asset_core(asset: &GeometryAsset, h: &mut impl Hasher) {
    asset.dim.hash(h);
    for x in asset.plane.origin.iter().chain(&asset.plane.rot) {
        x.to_bits().hash(h);
    }
    asset.features.len().hash(h);
    for f in &asset.features {
        hash_feature(f, h);
    }
    asset.regions.len().hash(h);
    for r in &asset.regions {
        r.name.hash(h);
        r.color.hash(h);
        r.note.hash(h);
    }
}

fn collect_sub_assets(asset: &GeometryAsset, all_assets: &[GeometryAsset]) -> Vec<GeometryAsset> {
    let mut visited = HashSet::new();
    let mut stack = vec![asset.id];
    let mut out = Vec::new();
    fn scan_feats(feats: &[GeomFeature], stack: &mut Vec<u32>) {
        for f in feats {
            match &f.shape {
                GeomOp::Extrude2D { profile, .. } | GeomOp::Revolve2D { profile, .. } => match profile.as_ref() {
                    ExtrudeTarget::Profile { asset_id, .. } => stack.push(*asset_id),
                    ExtrudeTarget::Inline { features } => scan_feats(features, stack),
                },
                _ => {}
            }
        }
    }
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        let cur = if id == asset.id {
            asset
        } else if let Some(found) = all_assets.iter().find(|a| a.id == id) {
            out.push(found.clone());
            found
        } else {
            continue;
        };
        scan_feats(&cur.features, &mut stack);
    }
    out
}

fn hash_sub_assets(asset: &GeometryAsset, all_assets: &[GeometryAsset], h: &mut impl Hasher) {
    let mut visited = HashSet::new();
    let mut stack = vec![asset.id];
    fn scan_feats(feats: &[GeomFeature], stack: &mut Vec<u32>) {
        for f in feats {
            match &f.shape {
                GeomOp::Extrude2D { profile, .. } | GeomOp::Revolve2D { profile, .. } => match profile.as_ref() {
                    ExtrudeTarget::Profile { asset_id, .. } => stack.push(*asset_id),
                    ExtrudeTarget::Inline { features } => scan_feats(features, stack),
                },
                _ => {}
            }
        }
    }
    while let Some(id) = stack.pop() {
        if !visited.insert(id) {
            continue;
        }
        let cur = if id == asset.id {
            asset
        } else if let Some(found) = all_assets.iter().find(|a| a.id == id) {
            found.id.hash(h);
            hash_asset_core(found, h);
            found
        } else {
            continue;
        };
        scan_feats(&cur.features, &mut stack);
    }
}

fn hash_env(env: &ParamEnv, h: &mut impl Hasher) {
    env.len().hash(h);
    for (k, (v, u)) in env {
        k.hash(h);
        v.to_bits().hash(h);
        u.hash(h);
    }
}

fn eval_cache_key(
    asset: &GeometryAsset,
    all_assets: &[GeometryAsset],
    env: &ParamEnv,
    watch_rev: u64,
) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    hash_asset_core(asset, &mut h);
    hash_env(env, &mut h);
    hash_sub_assets(asset, all_assets, &mut h);
    watch_rev.hash(&mut h);
    h.finish()
}

fn resolved_cache_key(asset: &GeometryAsset, mesh_key: &str) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    mesh_key.hash(&mut h);
    serde_json::to_string(&(&asset.interfaces, &asset.node_overrides, &asset.regions))
        .unwrap_or_default()
        .hash(&mut h);
    h.finish()
}

fn mesh_job_key(
    asset: &GeometryAsset,
    all_assets: &[GeometryAsset],
    env: &ParamEnv,
    watch_rev: u64,
) -> String {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    hash_asset_core(asset, &mut h);
    let spec = asset.effective_mesh_spec();
    spec.enabled.hash(&mut h);
    spec.shape.hash(&mut h);
    spec.preset.hash(&mut h);
    if spec.preset.is_none() {
        spec.size.to_bits().hash(&mut h);
        spec.min_size.to_bits().hash(&mut h);
        spec.growth.to_bits().hash(&mut h);
    }
    spec.auto_refine.hash(&mut h);
    spec.crease_angle.to_bits().hash(&mut h);
    hash_env(env, &mut h);
    hash_sub_assets(asset, all_assets, &mut h);
    watch_rev.hash(&mut h);
    let digest_input = format!("{:016x}", h.finish());
    sha256_hex(digest_input.as_bytes())
}

fn poll_or_start_eval(
    ctx: &egui::Context,
    st: &mut GeomEditorState,
    asset: &GeometryAsset,
    all_assets: &[GeometryAsset],
    env: &ParamEnv,
    key: u64,
) -> Option<Result<Arc<EvalOutcome>, String>> {
    if st.eval_key == key && st.eval_outcome.is_some() {
        st.eval_want = None;
        return st.eval_outcome.clone();
    }

    let mut finished = false;
    if let Some((jk, _, rx, cancel)) = &st.eval_job {
        if *jk != key {
            cancel.store(true, Ordering::Relaxed);
        }
        match rx.try_recv() {
            Ok(res) => {
                finished = true;
                if *jk == key && !cancel.load(Ordering::Relaxed) {
                    if let Ok(ref ok) = res {
                        st.last_good_eval = Some(ok.clone());
                    }
                    st.eval_key = key;
                    st.eval_outcome = Some(res);
                }
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                finished = true;
                if *jk == key {
                    st.eval_key = key;
                    st.eval_outcome = Some(Err("geometry evaluation worker stopped unexpectedly".into()));
                }
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
        }
    }
    if finished {
        st.eval_job = None;
    }

    if (st.eval_key != key || st.eval_outcome.is_none()) && st.eval_job.is_none() {
        if st.eval_want.as_ref().is_none_or(|(k, _)| *k != key) {
            st.eval_want = Some((key, Instant::now()));
        }
        let waited = st.eval_want.as_ref().map_or(0.0, |w| w.1.elapsed().as_secs_f64());
        if st.eval_immediate || waited >= 0.10 {
            st.eval_immediate = false;
            st.eval_want = None;
            let (tx, rx) = channel();
            let cancel = Arc::new(AtomicBool::new(false));
            let a_cl = asset.clone();
            let sub_cl = collect_sub_assets(asset, all_assets);
            let env_cl = env.clone();
            let ctx_cl = ctx.clone();
            let cflag = cancel.clone();
            st.eval_job = std::thread::Builder::new()
                .stack_size(32 << 20)
                .spawn(move || {
                    if !cflag.load(Ordering::Relaxed) {
                        let res = eval_asset_cached(&a_cl, &env_cl, Some(&sub_cl));
                        let _ = tx.send(res);
                    }
                    ctx_cl.request_repaint();
                })
                .ok()
                .map(|_| (key, Instant::now(), rx, cancel));
            if st.eval_job.is_none() {
                st.eval_key = key;
                st.eval_outcome = Some(Err("cannot spawn evaluation thread".into()));
            }
        } else {
            ctx.request_repaint_after(Duration::from_millis(35));
        }
    }

    st.eval_outcome.clone()
}

fn poll_or_start_mesh(
    ctx: &egui::Context,
    st: &mut GeomEditorState,
    asset: &GeometryAsset,
    all_assets: &[GeometryAsset],
    env: &ParamEnv,
    key: &str,
) -> Option<Result<Arc<Mesh>, String>> {
    if !asset.mesh_spec.as_ref().is_some_and(|s| s.enabled) {
        st.cancel_mesh_jobs();
        return None;
    }
    if st.last_mesh_key == key
        && let Some(m) = &st.last_mesh
    {
        st.mesh_want = None;
        st.mesh_now = false;
        return Some(Ok(m.clone()));
    }
    if !st.mesh_now
        && let Some(m) = mesh_asset_ready_with_assets(asset, env, Some(all_assets))
    {
        st.mesh_want = None;
        if let Some(j) = &st.mesh_job {
            j.3.store(true, Ordering::Relaxed);
        }
        if st.last_mesh_key != key {
            st.last_mesh_key = key.to_string();
            st.last_quality = Some(compute_mesh_quality(&m));
            st.last_report = None;
        }
        st.last_mesh = Some(m.clone());
        return Some(Ok(m));
    }
    if let Some((_, e)) = st.mesh_failed.as_ref().filter(|(k, _)| k == key) {
        st.mesh_now = false;
        return Some(Err(e.clone()));
    }

    let mut done: Option<Result<Arc<Mesh>, String>> = None;
    let mut finished = false;
    if let Some((k, _, rx, cancel)) = &st.mesh_job {
        if k != key {
            cancel.store(true, Ordering::Relaxed);
        }
        match rx.try_recv() {
            Ok(r) => {
                finished = true;
                if k == key && r.as_ref().err().is_none_or(|e| e != omp::fe::CANCELLED) {
                    done = Some(r);
                }
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                finished = true;
                if k == key {
                    done = Some(Err("the meshing worker stopped unexpectedly".into()));
                }
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {}
        }
    }
    if finished {
        st.mesh_job = None;
    }
    if done.is_none() && st.mesh_job.is_none() {
        if st.mesh_want.as_ref().is_none_or(|(k, _)| k != key) {
            st.mesh_want = Some((key.to_string(), Instant::now()));
        }
        let waited = st.mesh_want.as_ref().map_or(0.0, |w| w.1.elapsed().as_secs_f64());
        if st.mesh_now || waited >= 0.3 {
            st.mesh_now = false;
            st.mesh_want = None;
            let (tx, rx) = channel();
            let cancel = Arc::new(AtomicBool::new(false));
            let a_cl = asset.clone();
            let sub_cl = collect_sub_assets(asset, all_assets);
            let env_cl = env.clone();
            let ctx_cl = ctx.clone();
            let k_cl = key.to_string();
            let flag = cancel.clone();
            st.mesh_job = std::thread::Builder::new()
                .stack_size(64 << 20)
                .spawn(move || {
                    let _ = tx.send(mesh_asset_with_assets(&a_cl, &env_cl, Some(&sub_cl), Some(&flag)));
                    ctx_cl.request_repaint();
                })
                .ok()
                .map(|_| (k_cl, Instant::now(), rx, cancel));
            if st.mesh_job.is_none() {
                done = Some(Err("cannot spawn meshing thread".into()));
            }
        } else {
            ctx.request_repaint_after(Duration::from_millis(100));
        }
    }
    match done {
        Some(Ok(m)) => {
            st.last_mesh_key = key.to_string();
            st.last_quality = Some(compute_mesh_quality(&m));
            st.last_report = None;
            st.last_mesh = Some(m.clone());
            Some(Ok(m))
        }
        Some(Err(e)) => {
            st.mesh_failed = Some((key.to_string(), e.clone()));
            Some(Err(e))
        }
        None => None,
    }
}

fn geom_op_to_g2shape(op: &GeomOp, env: &ParamEnv) -> Option<G2Shape> {
    match op {
        GeomOp::Rect { center, size, angle_deg } => Some(G2Shape::Rect {
            center: [center[0].eval_unit(env, "m").ok()?, center[1].eval_unit(env, "m").ok()?],
            size: [size[0].eval_unit(env, "m").ok()?, size[1].eval_unit(env, "m").ok()?],
            angle_deg: angle_deg.eval_unit(env, "deg").ok()?,
        }),
        GeomOp::Circle { center, radius } => Some(G2Shape::Circle {
            center: [center[0].eval_unit(env, "m").ok()?, center[1].eval_unit(env, "m").ok()?],
            radius: radius.eval_unit(env, "m").ok()?,
        }),
        GeomOp::RegularPolygon { center, radius, sides, angle_deg } => Some(G2Shape::RegularPolygon {
            center: [center[0].eval_unit(env, "m").ok()?, center[1].eval_unit(env, "m").ok()?],
            radius: radius.eval_unit(env, "m").ok()?,
            sides: *sides,
            angle_deg: angle_deg.eval_unit(env, "deg").ok()?,
        }),
        GeomOp::Polygon { pts } => Some(G2Shape::Polygon {
            pts: pts
                .iter()
                .map(|p| Some([p[0].eval_unit(env, "m").ok()?, p[1].eval_unit(env, "m").ok()?]))
                .collect::<Option<Vec<_>>>()?,
        }),
        GeomOp::Polyline { pts, closed } => Some(G2Shape::Polyline {
            pts: pts
                .iter()
                .map(|p| Some([p[0].eval_unit(env, "m").ok()?, p[1].eval_unit(env, "m").ok()?]))
                .collect::<Option<Vec<_>>>()?,
            closed: *closed,
        }),
        GeomOp::Sketch { start, segs, closed } => Some(G2Shape::Sketch {
            start: [start[0].eval_unit(env, "m").ok()?, start[1].eval_unit(env, "m").ok()?],
            segs: segs.clone(),
            closed: *closed,
        }),
        _ => None,
    }
}

fn set_if_num(p: &mut ParamNum, val: f64) {
    if let ParamNum::Num(slot) = p {
        *slot = val;
    }
}

fn is_expr(p: &ParamNum) -> bool {
    matches!(p, ParamNum::Expr(_))
}

fn handle_is_fully_expr(op: &GeomOp, handle_idx: usize) -> bool {
    match op {
        GeomOp::Rect { center, size, .. } => match handle_idx {
            0 => is_expr(&center[0]) && is_expr(&center[1]),
            1 => is_expr(&size[0]),
            2 => is_expr(&size[1]),
            _ => false,
        },
        GeomOp::Circle { center, radius } => match handle_idx {
            0 => is_expr(&center[0]) && is_expr(&center[1]),
            1 => is_expr(radius),
            _ => false,
        },
        GeomOp::RegularPolygon { center, radius, angle_deg, .. } => match handle_idx {
            0 => is_expr(&center[0]) && is_expr(&center[1]),
            1 => is_expr(radius) && is_expr(angle_deg),
            _ => false,
        },
        GeomOp::Polygon { pts } => pts
            .get(handle_idx)
            .is_some_and(|p| is_expr(&p[0]) && is_expr(&p[1])),
        GeomOp::Polyline { pts, .. } => pts
            .get(handle_idx)
            .is_some_and(|p| is_expr(&p[0]) && is_expr(&p[1])),
        GeomOp::Sketch { start, .. } if handle_idx == 0 => is_expr(&start[0]) && is_expr(&start[1]),
        _ => false,
    }
}

fn handle_has_any_expr(op: &GeomOp, handle_idx: usize) -> bool {
    match op {
        GeomOp::Rect { center, size, .. } => match handle_idx {
            0 => is_expr(&center[0]) || is_expr(&center[1]),
            1 => is_expr(&size[0]),
            2 => is_expr(&size[1]),
            _ => false,
        },
        GeomOp::Circle { center, radius } => match handle_idx {
            0 => is_expr(&center[0]) || is_expr(&center[1]),
            1 => is_expr(radius),
            _ => false,
        },
        GeomOp::RegularPolygon { center, radius, angle_deg, .. } => match handle_idx {
            0 => is_expr(&center[0]) || is_expr(&center[1]),
            1 => is_expr(radius) || is_expr(angle_deg),
            _ => false,
        },
        GeomOp::Polygon { pts } => pts
            .get(handle_idx)
            .is_some_and(|p| is_expr(&p[0]) || is_expr(&p[1])),
        GeomOp::Polyline { pts, .. } => pts
            .get(handle_idx)
            .is_some_and(|p| is_expr(&p[0]) || is_expr(&p[1])),
        GeomOp::Sketch { start, .. } if handle_idx == 0 => is_expr(&start[0]) || is_expr(&start[1]),
        _ => false,
    }
}

fn apply_2d_handle(op: &mut GeomOp, env: &ParamEnv, handle_idx: usize, pos: P) {
    let Some(mut g2) = geom_op_to_g2shape(op, env) else {
        return;
    };
    g2.set_handle(handle_idx, pos);
    match (op, g2) {
        (
            GeomOp::Rect { center, size, .. },
            G2Shape::Rect { center: c, size: s, .. },
        ) => match handle_idx {
            0 => {
                set_if_num(&mut center[0], c[0]);
                set_if_num(&mut center[1], c[1]);
            }
            1 => set_if_num(&mut size[0], s[0]),
            2 => set_if_num(&mut size[1], s[1]),
            _ => {}
        },
        (
            GeomOp::Circle { center, radius },
            G2Shape::Circle { center: c, radius: r },
        ) => match handle_idx {
            0 => {
                set_if_num(&mut center[0], c[0]);
                set_if_num(&mut center[1], c[1]);
            }
            1 => set_if_num(radius, r),
            _ => {}
        },
        (
            GeomOp::RegularPolygon { center, radius, angle_deg, .. },
            G2Shape::RegularPolygon { center: c, radius: r, angle_deg: a, .. },
        ) => match handle_idx {
            0 => {
                set_if_num(&mut center[0], c[0]);
                set_if_num(&mut center[1], c[1]);
            }
            1 => {
                set_if_num(radius, r);
                set_if_num(angle_deg, a);
            }
            _ => {}
        },
        (GeomOp::Polygon { pts }, G2Shape::Polygon { pts: np }) => {
            if let (Some(pt), Some(&npt)) = (pts.get_mut(handle_idx), np.get(handle_idx)) {
                set_if_num(&mut pt[0], npt[0]);
                set_if_num(&mut pt[1], npt[1]);
            }
        }
        (GeomOp::Polyline { pts, .. }, G2Shape::Polyline { pts: np, .. }) => {
            if let (Some(pt), Some(&npt)) = (pts.get_mut(handle_idx), np.get(handle_idx)) {
                set_if_num(&mut pt[0], npt[0]);
                set_if_num(&mut pt[1], npt[1]);
                // Preserve pt[2]
            }
        }
        (GeomOp::Sketch { start, segs, .. }, G2Shape::Sketch { start: ns, segs: nsegs, .. }) => {
            if handle_idx == 0 {
                set_if_num(&mut start[0], ns[0]);
                set_if_num(&mut start[1], ns[1]);
            } else {
                *segs = nsegs;
            }
        }
        _ => {}
    }
}

fn is_modifier(op: &GeomOp) -> bool {
    matches!(
        op,
        GeomOp::Transform { .. }
            | GeomOp::Fillet { .. }
            | GeomOp::Chamfer { .. }
            | GeomOp::CompoundPartition { .. }
    )
}

fn geom_op_name(op: &GeomOp) -> &'static str {
    match op {
        GeomOp::Line { .. } => "Line",
        GeomOp::Arc { .. } => "Arc",
        GeomOp::Polyline { .. } => "Polyline",
        GeomOp::Helix { .. } => "Helix",
        GeomOp::Spline { .. } => "Spline",
        GeomOp::PointsCsv { .. } => "Points CSV",
        GeomOp::Rect { .. } => "Rectangle",
        GeomOp::Circle { .. } => "Circle",
        GeomOp::Ellipse { .. } => "Ellipse",
        GeomOp::Polygon { .. } => "Polygon",
        GeomOp::RegularPolygon { .. } => "Regular Polygon",
        GeomOp::AirfoilNaca { .. } => "NACA Airfoil",
        GeomOp::Sketch { closed: true, .. } => "Sketch",
        GeomOp::Sketch { closed: false, .. } => "Profile (Open)",
        GeomOp::ShellMeshImport { .. } => "Shell Mesh Import",
        GeomOp::Box { .. } => "Box",
        GeomOp::Sphere { .. } => "Sphere",
        GeomOp::Cylinder { .. } => "Cylinder",
        GeomOp::Cone { .. } => "Cone",
        GeomOp::Torus { .. } => "Torus",
        GeomOp::Ellipsoid { .. } => "Ellipsoid",
        GeomOp::Extrude2D { .. } => "Extrude 2D",
        GeomOp::Revolve2D { .. } => "Revolve 2D",
        GeomOp::SurfaceImport { .. } => "Surface Import",
        GeomOp::VolumeImport { .. } => "Volume Import",
        GeomOp::Transform { .. } => "Transform",
        GeomOp::Fillet { .. } => "Fillet",
        GeomOp::Chamfer { .. } => "Chamfer",
        GeomOp::CompoundPartition { .. } => "Compound Partition",
        GeomOp::Unknown => "Unknown (newer version)",
    }
}

fn feature_templates(dim: GeomDim) -> Vec<(&'static str, GeomOp, BoolOpOrMod)> {
    match dim {
        GeomDim::D1 => vec![
            ("Line", GeomOp::Line { a: v3_num([0.0; 3]), b: v3_num([1.0, 0.0, 0.0]) }, BoolOpOrMod::Union),
            ("Arc", GeomOp::Arc { center: v3_num([0.0; 3]), start: v3_num([0.5, 0.0, 0.0]), axis: v3_num([0.0, 0.0, 1.0]), angle_deg: ParamNum::Num(90.0) }, BoolOpOrMod::Union),
            ("Polyline", GeomOp::Polyline { pts: vec![v3_num([0.0; 3]), v3_num([0.5, 0.2, 0.0]), v3_num([1.0, 0.0, 0.0])], closed: false }, BoolOpOrMod::Union),
            ("Helix", GeomOp::Helix { center: v3_num([0.0; 3]), axis: v3_num([0.0, 0.0, 1.0]), radius: ParamNum::Num(0.1), pitch: ParamNum::Num(0.05), turns: ParamNum::Num(3.0) }, BoolOpOrMod::Union),
            ("Spline", GeomOp::Spline { ctrl: vec![v3_num([0.0; 3]), v3_num([0.4, 0.2, 0.0]), v3_num([0.8, -0.1, 0.0]), v3_num([1.2, 0.0, 0.0])], closed: false, samples: 48 }, BoolOpOrMod::Union),
            ("Points CSV", GeomOp::PointsCsv { src: ImportSource::default() }, BoolOpOrMod::Union),
            ("Transform", GeomOp::Transform { translate: v3_num([0.0; 3]), rot_deg: v3_num([0.0; 3]), scale: ParamNum::Num(1.0) }, BoolOpOrMod::Modify),
        ],
        GeomDim::D2 => vec![
            ("Rectangle", GeomOp::Rect { center: v2_num([0.0, 0.0]), size: v2_num([0.4, 0.2]), angle_deg: ParamNum::Num(0.0) }, BoolOpOrMod::Union),
            ("Circle", GeomOp::Circle { center: v2_num([0.0, 0.0]), radius: ParamNum::Num(0.15) }, BoolOpOrMod::Union),
            ("Ellipse", GeomOp::Ellipse { center: v2_num([0.0, 0.0]), semi: v2_num([0.2, 0.1]), angle_deg: ParamNum::Num(0.0) }, BoolOpOrMod::Union),
            ("Polygon", GeomOp::Polygon { pts: vec![v2_num([-0.2, -0.1]), v2_num([0.2, -0.1]), v2_num([0.0, 0.2])] }, BoolOpOrMod::Union),
            ("Regular Polygon", GeomOp::RegularPolygon { center: v2_num([0.0, 0.0]), radius: ParamNum::Num(0.15), sides: 6, angle_deg: ParamNum::Num(0.0) }, BoolOpOrMod::Union),
            ("NACA Airfoil", GeomOp::AirfoilNaca { code: "0012".into(), chord: ParamNum::Num(0.2), origin: v2_num([0.0, 0.0]), angle_deg: ParamNum::Num(0.0), n_pts: 80 }, BoolOpOrMod::Union),
            ("Sketch (Closed)", GeomOp::Sketch { start: v2_num([-0.15, 0.0]), segs: vec![Seg::Arc { mid: [0.0, 0.15], to: [0.15, 0.0] }, Seg::Line { to: [-0.15, 0.0] }], closed: true }, BoolOpOrMod::Union),
            ("Profile (Open)", GeomOp::Sketch { start: v2_num([0.0, 0.05]), segs: vec![Seg::Line { to: [0.3, 0.1] }], closed: false }, BoolOpOrMod::Union),
            ("Shell Mesh Import", GeomOp::ShellMeshImport { src: ImportSource::default() }, BoolOpOrMod::Union),
            ("Transform", GeomOp::Transform { translate: v3_num([0.0; 3]), rot_deg: v3_num([0.0; 3]), scale: ParamNum::Num(1.0) }, BoolOpOrMod::Modify),
        ],
        GeomDim::D3 => vec![
            ("Box", GeomOp::Box { center: v3_num([0.0; 3]), size: v3_num([0.2, 0.1, 0.1]), rot_deg: v3_num([0.0; 3]) }, BoolOpOrMod::Union),
            ("Sphere", GeomOp::Sphere { center: v3_num([0.0; 3]), radius: ParamNum::Num(0.1) }, BoolOpOrMod::Union),
            ("Cylinder", GeomOp::Cylinder { a: v3_num([0.0, 0.0, -0.05]), b: v3_num([0.0, 0.0, 0.05]), radius: ParamNum::Num(0.05) }, BoolOpOrMod::Union),
            ("Cone", GeomOp::Cone { a: v3_num([0.0, 0.0, -0.05]), b: v3_num([0.0, 0.0, 0.05]), ra: ParamNum::Num(0.06), rb: ParamNum::Num(0.02) }, BoolOpOrMod::Union),
            ("Torus", GeomOp::Torus { center: v3_num([0.0; 3]), axis: v3_num([0.0, 0.0, 1.0]), major: ParamNum::Num(0.1), minor: ParamNum::Num(0.03) }, BoolOpOrMod::Union),
            ("Ellipsoid", GeomOp::Ellipsoid { center: v3_num([0.0; 3]), semi: v3_num([0.1, 0.06, 0.04]) }, BoolOpOrMod::Union),
            ("Extrude 2D", GeomOp::Extrude2D {
                profile: Box::new(ExtrudeTarget::Inline { features: vec![GeomFeature { id: 1, name: "rect".into(), enabled: true, op: BoolOpOrMod::Union, region: None, shape: GeomOp::Rect { center: v2_num([0.0, 0.0]), size: v2_num([0.1, 0.1]), angle_deg: ParamNum::Num(0.0) } }] }),
                origin: v3_num([0.0; 3]),
                rot_deg: v3_num([0.0; 3]),
                dir: v3_num([0.0, 0.0, 0.2]),
            }, BoolOpOrMod::Union),
            ("Revolve 2D", GeomOp::Revolve2D {
                profile: Box::new(ExtrudeTarget::Inline { features: vec![GeomFeature { id: 1, name: "rect".into(), enabled: true, op: BoolOpOrMod::Union, region: None, shape: GeomOp::Rect { center: v2_num([0.1, 0.0]), size: v2_num([0.04, 0.08]), angle_deg: ParamNum::Num(0.0) } }] }),
                origin: v3_num([0.0; 3]),
                rot_deg: v3_num([0.0; 3]),
                axis_origin: v3_num([0.0; 3]),
                axis_dir: v3_num([0.0, 1.0, 0.0]),
                angle_deg: ParamNum::Num(360.0),
            }, BoolOpOrMod::Union),
            ("Surface Import", GeomOp::SurfaceImport { src: ImportSource::default() }, BoolOpOrMod::Union),
            ("Volume Import", GeomOp::VolumeImport { src: ImportSource::default() }, BoolOpOrMod::Union),
            ("Transform", GeomOp::Transform { translate: v3_num([0.0; 3]), rot_deg: v3_num([0.0; 3]), scale: ParamNum::Num(1.0) }, BoolOpOrMod::Modify),
            ("Fillet", GeomOp::Fillet { edge_ids: Vec::new(), radius: ParamNum::Num(0.005) }, BoolOpOrMod::Modify),
            ("Chamfer", GeomOp::Chamfer { edge_ids: Vec::new(), dist: ParamNum::Num(0.005) }, BoolOpOrMod::Modify),
            ("Compound Partition", GeomOp::CompoundPartition { targets: Vec::new() }, BoolOpOrMod::Partition),
        ],
    }
}

fn param_num_edit(ui: &mut egui::Ui, p: &mut ParamNum, unit: &str, ex: &ExprCtx) -> bool {
    let mut discrete = false;
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 3.0;
        match p {
            ParamNum::Num(v) => {
                if unit.is_empty() {
                    num_edit(ui, v);
                } else {
                    let uid = ui.scope_id().with("pnum_unit");
                    let mut disp = ui.data_mut(|d| d.get_temp::<String>(uid)).unwrap_or_default();
                    let disp_before = disp.clone();
                    props::num_with_unit(ui, uid, v, unit, &mut disp);
                    if disp != disp_before {
                        ui.data_mut(|d| d.insert_temp(uid, disp));
                    }
                }
                if ui
                    .small_button("fx")
                    .on_hover_text("Enter parametric expression using Case Setup parameters or [units]")
                    .clicked()
                {
                    *p = ParamNum::Expr(v.to_string());
                    discrete = true;
                }
            }
            ParamNum::Expr(s) => {
                expr_edit(ui, s, ex, unit, 92.0, "expr");
                let eval_res = ex.cases.eval_attr(s, ex.case, unit);
                let valid = eval_res.as_ref().is_ok_and(|v| v.is_finite());
                let btn = ui
                    .add_enabled(valid, egui::Button::new("#").small())
                    .on_hover_text("Switch back to fixed number")
                    .on_disabled_hover_text(match &eval_res {
                        Ok(_) => "Cannot convert: expression evaluates to a non-finite value".to_string(),
                        Err(e) => format!("Cannot convert: {e}"),
                    });
                if btn.clicked()
                    && let Ok(v) = eval_res
                    && v.is_finite()
                {
                    *p = ParamNum::Num(v);
                    discrete = true;
                }
            }
        }
    });
    discrete
}

fn param_v2_edit(ui: &mut egui::Ui, label: &str, v: &mut ParamV2, unit: &str, ex: &ExprCtx) -> bool {
    let mut discrete = false;
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new(label).small());
        discrete |= param_num_edit(ui, &mut v[0], unit, ex);
        discrete |= param_num_edit(ui, &mut v[1], unit, ex);
    });
    discrete
}

fn param_v3_edit(ui: &mut egui::Ui, label: &str, v: &mut ParamV3, unit: &str, ex: &ExprCtx) -> bool {
    let mut discrete = false;
    ui.label(RichText::new(label).small());
    ui.horizontal_wrapped(|ui| {
        discrete |= param_num_edit(ui, &mut v[0], unit, ex);
        discrete |= param_num_edit(ui, &mut v[1], unit, ex);
        discrete |= param_num_edit(ui, &mut v[2], unit, ex);
    });
    discrete
}

fn import_source_editor(
    ui: &mut egui::Ui,
    src: &mut ImportSource,
    feat_id: u32,
    ext: &[&str],
    embed: bool,
    actions: &mut Vec<InspectorAction>,
) -> bool {
    let mut discrete = false;
    ui.horizontal(|ui| {
        ui.label(RichText::new("file").small());
        ui.add(egui::TextEdit::singleline(&mut src.path).desired_width(135.0).hint_text("path"));
        if ui
            .add(egui::Button::new(icons::atom_sized(ic::FOLDER_OPEN, 14.0)).small())
            .on_hover_text("Browse…")
            .clicked()
        {
            let mut d = rfd::FileDialog::new();
            if !ext.is_empty() {
                d = d.add_filter("Geometry", ext);
            }
            if let Some(p) = d.pick_file() {
                src.path = p.display().to_string();
                if embed {
                    actions.push(InspectorAction::ReloadImport {
                        feat_id,
                        path: p,
                        embed: true,
                    });
                } else {
                    src.embedded_b64 = None;
                    src.sha256 = None;
                    discrete = true;
                }
            }
        }
        if !src.path.is_empty()
            && ui
                .add(egui::Button::new(icons::atom_sized(ic::RELOAD, 14.0)).small())
                .on_hover_text(if embed {
                    "Reload file from disk and refresh embedded bytes"
                } else {
                    "Refresh path-based import (clear embedded bytes)"
                })
                .clicked()
        {
            if embed {
                actions.push(InspectorAction::ReloadImport {
                    feat_id,
                    path: PathBuf::from(&src.path),
                    embed: true,
                });
            } else {
                src.embedded_b64 = None;
                src.sha256 = None;
                discrete = true;
            }
        }
    });
    if src.embedded_b64.is_some() {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Embedded in model").small().weak());
            if ui.small_button("Unembed").clicked() {
                src.embedded_b64 = None;
                src.sha256 = None;
                discrete = true;
            }
        });
    }
    ui.horizontal_wrapped(|ui| {
        ui.label(RichText::new("scale").small());
        let scale_spd = (src.scale.abs() * 0.01).max(1e-4);
        numfield::bounded_sci(ui, &mut src.scale, 1e-9, 1e9, scale_spd);
        ui.label(RichText::new("crease°").small());
        numfield::bounded_drag(ui, &mut src.crease, 0.0, 180.0, |dv| dv.speed(0.5).suffix("°"));
    });
    ui.horizontal(|ui| {
        ui.label(RichText::new("offset").small());
        for val in &mut src.offset {
            num_edit(ui, val);
        }
    });
    discrete
}

#[allow(clippy::too_many_arguments)]
fn geom_op_editor(
    ui: &mut egui::Ui,
    shape: &mut GeomOp,
    feat_id: u32,
    all_assets: &[GeometryAsset],
    self_id: u32,
    feature_choices: &[(u32, String)],
    st: &mut GeomEditorState,
    ex: &ExprCtx,
) -> (bool, Vec<InspectorAction>) {
    let mut discrete = false;
    let mut actions = Vec::new();
    let embed = st.embed_imports;
    match shape {
        GeomOp::Line { .. }
        | GeomOp::Arc { .. }
        | GeomOp::Polyline { .. }
        | GeomOp::Helix { .. }
        | GeomOp::Spline { .. }
        | GeomOp::PointsCsv { .. } => {
            discrete |= geom_op_1d_editor(ui, shape, feat_id, embed, ex, &mut actions);
        }
        GeomOp::Rect { .. }
        | GeomOp::Circle { .. }
        | GeomOp::Ellipse { .. }
        | GeomOp::Polygon { .. }
        | GeomOp::RegularPolygon { .. }
        | GeomOp::AirfoilNaca { .. }
        | GeomOp::Sketch { .. }
        | GeomOp::ShellMeshImport { .. } => {
            discrete |= geom_op_2d_editor(ui, shape, feat_id, embed, ex, &mut actions);
        }
        GeomOp::Box { .. }
        | GeomOp::Sphere { .. }
        | GeomOp::Cylinder { .. }
        | GeomOp::Cone { .. }
        | GeomOp::Torus { .. }
        | GeomOp::Ellipsoid { .. }
        | GeomOp::Extrude2D { .. }
        | GeomOp::Revolve2D { .. }
        | GeomOp::SurfaceImport { .. }
        | GeomOp::VolumeImport { .. } => {
            discrete |= geom_op_3d_editor(ui, shape, feat_id, all_assets, self_id, st, ex, &mut actions);
        }
        GeomOp::Transform { .. }
        | GeomOp::Fillet { .. }
        | GeomOp::Chamfer { .. }
        | GeomOp::CompoundPartition { .. } => {
            discrete |= geom_op_mod_editor(ui, shape, feat_id, self_id, feature_choices, st, ex);
        }
        GeomOp::Unknown => {
            ui.label(
                RichText::new("Unknown operation from a newer version; left unmodified.")
                    .small()
                    .color(theme::warn(ui.visuals().dark_mode)),
            );
        }
    }
    (discrete, actions)
}

fn geom_op_1d_editor(
    ui: &mut egui::Ui,
    shape: &mut GeomOp,
    feat_id: u32,
    embed: bool,
    ex: &ExprCtx,
    actions: &mut Vec<InspectorAction>,
) -> bool {
    let mut discrete = false;
    match shape {
        GeomOp::Line { a, b } => {
            discrete |= param_v3_edit(ui, "A [m]", a, "m", ex);
            discrete |= param_v3_edit(ui, "B [m]", b, "m", ex);
        }
        GeomOp::Arc { center, start, axis, angle_deg } => {
            discrete |= param_v3_edit(ui, "center [m]", center, "m", ex);
            discrete |= param_v3_edit(ui, "start [m]", start, "m", ex);
            discrete |= param_v3_edit(ui, "axis", axis, "", ex);
            ui.horizontal(|ui| {
                ui.label(RichText::new("angle°").small());
                discrete |= param_num_edit(ui, angle_deg, "deg", ex);
            });
        }
        GeomOp::Polyline { pts, closed } => {
            if ui.checkbox(closed, "Closed").changed() {
                discrete = true;
            }
            let mut rm = None;
            for (k, p) in pts.iter_mut().enumerate() {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(format!("p{k}")).small());
                    discrete |= param_num_edit(ui, &mut p[0], "m", ex);
                    discrete |= param_num_edit(ui, &mut p[1], "m", ex);
                    discrete |= param_num_edit(ui, &mut p[2], "m", ex);
                    if ui.small_button("×").clicked() {
                        rm = Some(k);
                    }
                });
            }
            if let Some(k) = rm.filter(|_| pts.len() > 2) {
                pts.remove(k);
                discrete = true;
            }
            if ui.small_button("+ point").clicked() {
                pts.push(v3_num([0.1, 0.0, 0.0]));
                discrete = true;
            }
        }
        GeomOp::Helix { center, axis, radius, pitch, turns } => {
            discrete |= param_v3_edit(ui, "center [m]", center, "m", ex);
            discrete |= param_v3_edit(ui, "axis", axis, "", ex);
            ui.horizontal(|ui| {
                ui.label(RichText::new("radius [m]").small());
                discrete |= param_num_edit(ui, radius, "m", ex);
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("pitch [m]").small());
                discrete |= param_num_edit(ui, pitch, "m", ex);
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("turns").small());
                discrete |= param_num_edit(ui, turns, "", ex);
            });
        }
        GeomOp::Spline { ctrl, closed, samples } => {
            if ui.checkbox(closed, "Closed").changed() {
                discrete = true;
            }
            ui.horizontal(|ui| {
                ui.label(RichText::new("samples").small());
                super::numfield::bounded_drag(ui, samples, (8) as f64, (500) as f64, |dv| dv);
            });
            let mut rm = None;
            for (k, p) in ctrl.iter_mut().enumerate() {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(format!("c{k}")).small());
                    discrete |= param_num_edit(ui, &mut p[0], "m", ex);
                    discrete |= param_num_edit(ui, &mut p[1], "m", ex);
                    discrete |= param_num_edit(ui, &mut p[2], "m", ex);
                    if ui.small_button("×").clicked() {
                        rm = Some(k);
                    }
                });
            }
            if let Some(k) = rm.filter(|_| ctrl.len() > 2) {
                ctrl.remove(k);
                discrete = true;
            }
            if ui.small_button("+ control pt").clicked() {
                ctrl.push(v3_num([0.2, 0.0, 0.0]));
                discrete = true;
            }
        }
        GeomOp::PointsCsv { src } => {
            discrete |= import_source_editor(ui, src, feat_id, &["csv", "txt", "dat"], embed, actions);
        }
        _ => {}
    }
    discrete
}

fn geom_op_2d_editor(
    ui: &mut egui::Ui,
    shape: &mut GeomOp,
    feat_id: u32,
    embed: bool,
    ex: &ExprCtx,
    actions: &mut Vec<InspectorAction>,
) -> bool {
    let mut discrete = false;
    match shape {
        GeomOp::Rect { center, size, angle_deg } => {
            discrete |= param_v2_edit(ui, "center [m]", center, "m", ex);
            discrete |= param_v2_edit(ui, "size [m]", size, "m", ex);
            ui.horizontal(|ui| {
                ui.label(RichText::new("angle°").small());
                discrete |= param_num_edit(ui, angle_deg, "deg", ex);
            });
        }
        GeomOp::Circle { center, radius } => {
            discrete |= param_v2_edit(ui, "center [m]", center, "m", ex);
            ui.horizontal(|ui| {
                ui.label(RichText::new("radius [m]").small());
                discrete |= param_num_edit(ui, radius, "m", ex);
            });
        }
        GeomOp::Ellipse { center, semi, angle_deg } => {
            discrete |= param_v2_edit(ui, "center [m]", center, "m", ex);
            discrete |= param_v2_edit(ui, "semi [m]", semi, "m", ex);
            ui.horizontal(|ui| {
                ui.label(RichText::new("angle°").small());
                discrete |= param_num_edit(ui, angle_deg, "deg", ex);
            });
        }
        GeomOp::Polygon { pts } => {
            let mut rm = None;
            for (k, p) in pts.iter_mut().enumerate() {
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(format!("p{k}")).small());
                    discrete |= param_num_edit(ui, &mut p[0], "m", ex);
                    discrete |= param_num_edit(ui, &mut p[1], "m", ex);
                    if ui.small_button("×").clicked() {
                        rm = Some(k);
                    }
                });
            }
            if let Some(k) = rm.filter(|_| pts.len() > 3) {
                pts.remove(k);
                discrete = true;
            }
            if ui.small_button("+ vertex").clicked() {
                pts.push(v2_num([0.1, 0.1]));
                discrete = true;
            }
        }
        GeomOp::RegularPolygon { center, radius, sides, angle_deg } => {
            discrete |= param_v2_edit(ui, "center [m]", center, "m", ex);
            ui.horizontal(|ui| {
                ui.label(RichText::new("radius [m]").small());
                discrete |= param_num_edit(ui, radius, "m", ex);
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("sides").small());
                super::numfield::bounded_drag(ui, sides, (3) as f64, (256) as f64, |dv| dv);
                ui.label(RichText::new("angle°").small());
                discrete |= param_num_edit(ui, angle_deg, "deg", ex);
            });
        }
        GeomOp::AirfoilNaca { code, chord, origin, angle_deg, n_pts } => {
            ui.horizontal(|ui| {
                ui.label(RichText::new("NACA").small());
                ui.add(egui::TextEdit::singleline(code).desired_width(70.0));
                ui.label(RichText::new("pts").small());
                super::numfield::bounded_drag(ui, n_pts, (16) as f64, (400) as f64, |dv| dv);
            });
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("chord [m]").small());
                discrete |= param_num_edit(ui, chord, "m", ex);
                ui.label(RichText::new("angle°").small());
                discrete |= param_num_edit(ui, angle_deg, "deg", ex);
            });
            discrete |= param_v2_edit(ui, "origin [m]", origin, "m", ex);
        }
        GeomOp::Sketch { start, segs, closed } => {
            if ui.checkbox(closed, "Closed (region) instead of open profile").changed() {
                discrete = true;
            }
            discrete |= param_v2_edit(ui, "start [m]", start, "m", ex);
            let mut rm = None;
            for (k, s) in segs.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("{}. {}", k + 1, s.kind())).small().strong());
                    if ui.small_button("×").clicked() {
                        rm = Some(k);
                    }
                });
                match s {
                    Seg::Line { to } => {
                        ui.horizontal(|ui| {
                            ui.label("to");
                            num_edit(ui, &mut to[0]);
                            num_edit(ui, &mut to[1]);
                        });
                    }
                    Seg::Arc { mid, to } => {
                        ui.horizontal(|ui| {
                            ui.label("mid");
                            num_edit(ui, &mut mid[0]);
                            num_edit(ui, &mut mid[1]);
                        });
                        ui.horizontal(|ui| {
                            ui.label("to");
                            num_edit(ui, &mut to[0]);
                            num_edit(ui, &mut to[1]);
                        });
                    }
                    Seg::Quad { c, to } => {
                        ui.horizontal(|ui| {
                            ui.label("ctrl");
                            num_edit(ui, &mut c[0]);
                            num_edit(ui, &mut c[1]);
                        });
                        ui.horizontal(|ui| {
                            ui.label("to");
                            num_edit(ui, &mut to[0]);
                            num_edit(ui, &mut to[1]);
                        });
                    }
                    Seg::Cubic { c1, c2, to } => {
                        ui.horizontal(|ui| {
                            ui.label("c1");
                            num_edit(ui, &mut c1[0]);
                            num_edit(ui, &mut c1[1]);
                        });
                        ui.horizontal(|ui| {
                            ui.label("c2");
                            num_edit(ui, &mut c2[0]);
                            num_edit(ui, &mut c2[1]);
                        });
                        ui.horizontal(|ui| {
                            ui.label("to");
                            num_edit(ui, &mut to[0]);
                            num_edit(ui, &mut to[1]);
                        });
                    }
                    Seg::Spline { through } => {
                        for p in through.iter_mut() {
                            ui.horizontal(|ui| {
                                num_edit(ui, &mut p[0]);
                                num_edit(ui, &mut p[1]);
                            });
                        }
                        if ui.small_button("+ spline pt").clicked() {
                            let l = through.last().copied().unwrap_or([0.0, 0.0]);
                            through.push([l[0] + 0.05, l[1]]);
                            discrete = true;
                        }
                    }
                }
            }
            if let Some(k) = rm {
                segs.remove(k);
                discrete = true;
            }
            let last = segs.last().map(|s| s.end()).unwrap_or([0.0, 0.0]);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Add seg:").small());
                if ui.small_button("Line").clicked() {
                    segs.push(Seg::Line { to: [last[0] + 0.1, last[1]] });
                    discrete = true;
                }
                if ui.small_button("Arc").clicked() {
                    segs.push(Seg::Arc { mid: [last[0] + 0.05, last[1] + 0.05], to: [last[0] + 0.1, last[1]] });
                    discrete = true;
                }
                if ui.small_button("Quad").clicked() {
                    segs.push(Seg::Quad { c: [last[0] + 0.05, last[1] + 0.05], to: [last[0] + 0.1, last[1]] });
                    discrete = true;
                }
                if ui.small_button("Cubic").clicked() {
                    segs.push(Seg::Cubic { c1: [last[0] + 0.03, last[1] + 0.05], c2: [last[0] + 0.07, last[1] + 0.05], to: [last[0] + 0.1, last[1]] });
                    discrete = true;
                }
            });
        }
        GeomOp::ShellMeshImport { src } => {
            discrete |= import_source_editor(ui, src, feat_id, &["stl", "obj", "msh", "inp"], embed, actions);
        }
        _ => {}
    }
    discrete
}

#[allow(clippy::too_many_arguments)]
fn geom_op_3d_editor(
    ui: &mut egui::Ui,
    shape: &mut GeomOp,
    feat_id: u32,
    all_assets: &[GeometryAsset],
    self_id: u32,
    st: &mut GeomEditorState,
    ex: &ExprCtx,
    actions: &mut Vec<InspectorAction>,
) -> bool {
    let mut discrete = false;
    let embed = st.embed_imports;
    match shape {
        GeomOp::Box { center, size, rot_deg } => {
            discrete |= param_v3_edit(ui, "center [m]", center, "m", ex);
            discrete |= param_v3_edit(ui, "size [m]", size, "m", ex);
            discrete |= param_v3_edit(ui, "rot [deg]", rot_deg, "deg", ex);
        }
        GeomOp::Sphere { center, radius } => {
            discrete |= param_v3_edit(ui, "center [m]", center, "m", ex);
            ui.horizontal(|ui| {
                ui.label(RichText::new("radius [m]").small());
                discrete |= param_num_edit(ui, radius, "m", ex);
            });
        }
        GeomOp::Cylinder { a, b, radius } => {
            discrete |= param_v3_edit(ui, "end A [m]", a, "m", ex);
            discrete |= param_v3_edit(ui, "end B [m]", b, "m", ex);
            ui.horizontal(|ui| {
                ui.label(RichText::new("radius [m]").small());
                discrete |= param_num_edit(ui, radius, "m", ex);
            });
        }
        GeomOp::Cone { a, b, ra, rb } => {
            discrete |= param_v3_edit(ui, "end A [m]", a, "m", ex);
            discrete |= param_v3_edit(ui, "end B [m]", b, "m", ex);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("rA [m]").small());
                discrete |= param_num_edit(ui, ra, "m", ex);
                ui.label(RichText::new("rB [m]").small());
                discrete |= param_num_edit(ui, rb, "m", ex);
            });
        }
        GeomOp::Torus { center, axis, major, minor } => {
            discrete |= param_v3_edit(ui, "center [m]", center, "m", ex);
            discrete |= param_v3_edit(ui, "axis", axis, "", ex);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("major R").small());
                discrete |= param_num_edit(ui, major, "m", ex);
                ui.label(RichText::new("minor r").small());
                discrete |= param_num_edit(ui, minor, "m", ex);
            });
        }
        GeomOp::Ellipsoid { center, semi } => {
            discrete |= param_v3_edit(ui, "center [m]", center, "m", ex);
            discrete |= param_v3_edit(ui, "semi [m]", semi, "m", ex);
        }
        GeomOp::Extrude2D { profile, origin, rot_deg, dir } => {
            discrete |= extrude_target_editor(ui, profile, feat_id, all_assets, self_id, st, ex, actions);
            discrete |= param_v3_edit(ui, "origin [m]", origin, "m", ex);
            discrete |= param_v3_edit(ui, "rot [deg]", rot_deg, "deg", ex);
            discrete |= param_v3_edit(ui, "dir [m]", dir, "m", ex);
        }
        GeomOp::Revolve2D { profile, origin, rot_deg, axis_origin, axis_dir, angle_deg } => {
            discrete |= extrude_target_editor(ui, profile, feat_id, all_assets, self_id, st, ex, actions);
            discrete |= param_v3_edit(ui, "origin [m]", origin, "m", ex);
            discrete |= param_v3_edit(ui, "rot [deg]", rot_deg, "deg", ex);
            discrete |= param_v3_edit(ui, "axis origin [m]", axis_origin, "m", ex);
            discrete |= param_v3_edit(ui, "axis dir", axis_dir, "", ex);
            ui.horizontal(|ui| {
                ui.label(RichText::new("angle°").small());
                discrete |= param_num_edit(ui, angle_deg, "deg", ex);
            });
        }
        GeomOp::SurfaceImport { src } => {
            discrete |= import_source_editor(
                ui,
                src,
                feat_id,
                &["step", "stp", "iges", "igs", "brep", "brp", "stl", "obj"],
                embed,
                actions,
            );
        }
        GeomOp::VolumeImport { src } => {
            discrete |= import_source_editor(
                ui,
                src,
                feat_id,
                &["msh", "inp", "node", "ele", "bdf", "nas", "dat"],
                embed,
                actions,
            );
        }
        _ => {}
    }
    discrete
}

fn geom_op_mod_editor(
    ui: &mut egui::Ui,
    shape: &mut GeomOp,
    feat_id: u32,
    self_id: u32,
    feature_choices: &[(u32, String)],
    st: &mut GeomEditorState,
    ex: &ExprCtx,
) -> bool {
    let mut discrete = false;
    match shape {
        GeomOp::Transform { translate, rot_deg, scale } => {
            discrete |= param_v3_edit(ui, "translate [m]", translate, "m", ex);
            discrete |= param_v3_edit(ui, "rot [deg]", rot_deg, "deg", ex);
            ui.horizontal(|ui| {
                ui.label(RichText::new("scale").small());
                discrete |= param_num_edit(ui, scale, "", ex);
            });
        }
        GeomOp::Fillet { edge_ids, radius } => {
            ui.horizontal(|ui| {
                ui.label(RichText::new("radius [m]").small());
                discrete |= param_num_edit(ui, radius, "m", ex);
            });
            edge_ids_picker_row(ui, self_id, feat_id, edge_ids, st, &mut discrete);
        }
        GeomOp::Chamfer { edge_ids, dist } => {
            ui.horizontal(|ui| {
                ui.label(RichText::new("dist [m]").small());
                discrete |= param_num_edit(ui, dist, "m", ex);
            });
            edge_ids_picker_row(ui, self_id, feat_id, edge_ids, st, &mut discrete);
        }
        GeomOp::CompoundPartition { targets } => {
            ui.label(RichText::new("Target features:").small().strong());
            let siblings: Vec<&(u32, String)> = feature_choices
                .iter()
                .filter(|(id, _)| *id != feat_id)
                .collect();
            if siblings.is_empty() {
                ui.label(RichText::new("Add solid features above to partition.").small().weak());
            } else {
                for (sid, sname) in siblings {
                    let mut checked = targets.contains(sid);
                    if ui.checkbox(&mut checked, format!("#{sid} {sname}")).changed() {
                        if checked {
                            targets.push(*sid);
                            targets.sort_unstable();
                            targets.dedup();
                        } else {
                            targets.retain(|id| id != sid);
                        }
                        discrete = true;
                    }
                }
            }
            discrete |= u32_list_edit(
                ui,
                ("cp_targets", self_id, feat_id),
                "target feature IDs",
                targets,
            );
        }
        _ => {}
    }
    discrete
}

fn edge_ids_picker_row(
    ui: &mut egui::Ui,
    asset_id: u32,
    feat_id: u32,
    edge_ids: &mut Vec<u32>,
    st: &mut GeomEditorState,
    discrete: &mut bool,
) {
    let picking = st.pick_mode == GeomPickMode::PickFeatureEdges(feat_id);
    ui.horizontal(|ui| {
        if ui
            .selectable_label(picking, if picking { "Done picking" } else { "Pick edges" })
            .on_hover_text("Click edges in the 3D viewport to add/remove them")
            .clicked()
        {
            st.pick_mode = if picking {
                GeomPickMode::None
            } else {
                st.set_status("Click edges in the 3D viewport to toggle them");
                GeomPickMode::PickFeatureEdges(feat_id)
            };
        }
        if !edge_ids.is_empty() && ui.small_button("Clear").clicked() {
            edge_ids.clear();
            *discrete = true;
        }
    });
    *discrete |= u32_list_edit(
        ui,
        ("edge_ids", asset_id, feat_id),
        "edge IDs (empty = all)",
        edge_ids,
    );
}

#[allow(clippy::too_many_arguments)]
fn extrude_target_editor(
    ui: &mut egui::Ui,
    target: &mut ExtrudeTarget,
    feat_id: u32,
    all_assets: &[GeometryAsset],
    self_id: u32,
    st: &mut GeomEditorState,
    ex: &ExprCtx,
    actions: &mut Vec<InspectorAction>,
) -> bool {
    let mut discrete = false;
    let d2_assets: Vec<&GeometryAsset> = all_assets
        .iter()
        .filter(|a| a.dim == GeomDim::D2 && a.id != self_id)
        .collect();
    ui.horizontal(|ui| {
        ui.label(RichText::new("2D Profile").small());
        let cur = match target {
            ExtrudeTarget::Inline { features } => format!("Inline ({} feat)", features.len()),
            ExtrudeTarget::Profile { asset_id, .. } => d2_assets
                .iter()
                .find(|a| a.id == *asset_id)
                .map(|a| a.name.clone())
                .unwrap_or_else(|| format!("Asset #{asset_id}")),
        };
        egui::ComboBox::from_id_salt(("ext_prof", feat_id))
            .selected_text(cur)
            .show_ui(ui, |ui| {
                let is_inline = matches!(target, ExtrudeTarget::Inline { .. });
                if ui.selectable_label(is_inline, "Inline 2D sketch").clicked() && !is_inline {
                    *target = ExtrudeTarget::Inline {
                        features: vec![GeomFeature {
                            id: 1,
                            name: "rect".into(),
                            enabled: true,
                            op: BoolOpOrMod::Union,
                            region: None,
                            shape: GeomOp::Rect {
                                center: v2_num([0.0, 0.0]),
                                size: v2_num([0.1, 0.1]),
                                angle_deg: ParamNum::Num(0.0),
                            },
                        }],
                    };
                    discrete = true;
                }
                for a in &d2_assets {
                    let sel = matches!(target, ExtrudeTarget::Profile { asset_id, .. } if *asset_id == a.id);
                    if ui.selectable_label(sel, &a.name).clicked() && !sel {
                        *target = ExtrudeTarget::Profile {
                            asset_id: a.id,
                            profile: None,
                        };
                        discrete = true;
                    }
                }
            });
    });

    if let ExtrudeTarget::Inline { features } = target {
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Inline 2D Features").small().strong());
                if ui
                    .small_button("Promote to 2D Asset")
                    .on_hover_text("Create a standalone reusable 2D Geometry Asset from these inline features")
                    .clicked()
                {
                    actions.push(InspectorAction::PromoteInlineProfile {
                        feat_id,
                        features: features.clone(),
                    });
                }
            });
            let mut rm = None;
            let mut mv = None;
            let n = features.len();
            for (k, subf) in features.iter_mut().enumerate() {
                ui.separator();
                ui.horizontal_wrapped(|ui| {
                    if ui.checkbox(&mut subf.enabled, "").changed() {
                        discrete = true;
                    }
                    ui.label(RichText::new(format!("#{}", subf.id)).monospace().small().weak());
                    ui.add(egui::TextEdit::singleline(&mut subf.name).desired_width(85.0));
                    egui::ComboBox::from_id_salt(("inl_op", feat_id, subf.id))
                        .selected_text(subf.op.name())
                        .width(80.0)
                        .show_ui(ui, |ui| {
                            for op in [BoolOpOrMod::Union, BoolOpOrMod::Subtract, BoolOpOrMod::Intersect] {
                                if ui.selectable_value(&mut subf.op, op, op.name()).changed() {
                                    discrete = true;
                                }
                            }
                        });
                    if k > 0 && ui.small_button("↑").clicked() {
                        mv = Some((k, -1));
                    }
                    if k + 1 < n && ui.small_button("↓").clicked() {
                        mv = Some((k, 1));
                    }
                    if ui.small_button("×").clicked() {
                        rm = Some(k);
                    }
                });
                let sfid = subf.id;
                let (dc, acts) = geom_op_editor(ui, &mut subf.shape, sfid, all_assets, self_id, &[], st, ex);
                discrete |= dc;
                actions.extend(acts);
            }
            if let Some((k, d)) = mv {
                features.swap(k, (k as isize + d) as usize);
                discrete = true;
            }
            if let Some(k) = rm {
                features.remove(k);
                discrete = true;
            }
            ui.menu_button("+ Add inline 2D feature", |ui| {
                for (label, shape, op) in feature_templates(GeomDim::D2) {
                    if ui.button(label).clicked() {
                        let nid = features.iter().map(|f| f.id).max().unwrap_or(0) + 1;
                        features.push(GeomFeature {
                            id: nid,
                            name: format!("{label}{nid}"),
                            enabled: true,
                            op,
                            region: None,
                            shape,
                        });
                        discrete = true;
                        ui.close();
                    }
                }
            });
        });
    }
    discrete
}

fn u32_list_edit(ui: &mut egui::Ui, id_salt: impl Hash + std::fmt::Debug, hint: &str, ids: &mut Vec<u32>) -> bool {
    let state_id = ui.make_persistent_id(id_salt);
    let mut state: (String, Vec<u32>) = ui
        .data_mut(|d| d.get_temp::<(String, Vec<u32>)>(state_id))
        .unwrap_or_else(|| {
            let txt = ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", ");
            (txt, ids.clone())
        });
    if state.1 != *ids {
        state.0 = ids.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(", ");
        state.1 = ids.clone();
    }
    let mut changed = false;
    let r = ui.add(egui::TextEdit::singleline(&mut state.0).hint_text(hint).desired_width(190.0));
    if r.changed() {
        let parsed: Vec<u32> = state
            .0
            .split([',', ' ', ';'])
            .filter_map(|t| t.trim().parse::<u32>().ok())
            .collect();
        *ids = parsed.clone();
        state.1 = parsed;
        changed = true;
    }
    ui.data_mut(|d| d.insert_temp(state_id, state));
    changed
}

fn geom_sel_name(s: &GeomSelector) -> &'static str {
    match s {
        GeomSelector::CadFace { .. } => "CAD Face",
        GeomSelector::CadEdge { .. } => "CAD Edge",
        GeomSelector::CadVertex { .. } => "CAD Vertex",
        GeomSelector::Tangent { .. } => "Tangent Chain",
        GeomSelector::TangentEdge { .. } => "Tangent Edge",
        GeomSelector::Plane { .. } => "Plane",
        GeomSelector::Box { .. } => "Box",
        GeomSelector::Sphere { .. } => "Sphere",
        GeomSelector::Paint { .. } => "Paint Brush",
        GeomSelector::Nearest { .. } => "Nearest Point",
        GeomSelector::Region { .. } => "Region",
        GeomSelector::All => "All",
    }
}

fn f3_edit(ui: &mut egui::Ui, label: &str, v: &mut [f64; 3]) {
    ui.horizontal(|ui| {
        ui.label(RichText::new(label).small());
        for val in v.iter_mut() {
            num_edit(ui, val);
        }
    });
}

fn geom_sel_editor(ui: &mut egui::Ui, sel: &mut GeomSelector, regions: &[RegionTag]) {
    let tip_cad = "feature: 0 refers to the evaluated body; without OCCT, raw indices can shift after edits";
    match sel {
        GeomSelector::CadFace { feature, face } => {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("feat").small()).on_hover_text(tip_cad);
                numfield::bounded_drag(ui, feature, 0.0, u32::MAX as f64, |dv| dv.speed(0.2)).on_hover_text(tip_cad);
                ui.label(RichText::new("face").small());
                numfield::bounded_drag(ui, face, 0.0, u32::MAX as f64, |dv| dv.speed(0.2));
            });
        }
        GeomSelector::CadEdge { feature, edge } => {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("feat").small()).on_hover_text(tip_cad);
                numfield::bounded_drag(ui, feature, 0.0, u32::MAX as f64, |dv| dv.speed(0.2)).on_hover_text(tip_cad);
                ui.label(RichText::new("edge").small());
                numfield::bounded_drag(ui, edge, 0.0, u32::MAX as f64, |dv| dv.speed(0.2));
            });
        }
        GeomSelector::CadVertex { feature, vertex } => {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("feat").small()).on_hover_text(tip_cad);
                numfield::bounded_drag(ui, feature, 0.0, u32::MAX as f64, |dv| dv.speed(0.2)).on_hover_text(tip_cad);
                ui.label(RichText::new("vertex").small());
                numfield::bounded_drag(ui, vertex, 0.0, u32::MAX as f64, |dv| dv.speed(0.2));
            });
        }
        GeomSelector::Tangent { seed, angle_deg } => {
            f3_edit(ui, "seed", seed);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("angle°").small());
                numfield::bounded_drag(ui, angle_deg, 0.0, 180.0, |dv| dv.speed(0.5).suffix("°"));
            });
        }
        GeomSelector::TangentEdge { seed, angle_deg, crease } => {
            f3_edit(ui, "seed", seed);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("angle°").small());
                numfield::bounded_drag(ui, angle_deg, 0.0, 180.0, |dv| dv.speed(0.5).suffix("°"));
                ui.label(RichText::new("crease°").small());
                numfield::bounded_drag(ui, crease, 0.0, 180.0, |dv| dv.speed(0.5).suffix("°"));
            });
        }
        GeomSelector::Plane { point, normal, tol } => {
            f3_edit(ui, "point", point);
            f3_edit(ui, "normal", normal);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("tol").small());
                numfield::bounded_sci(ui, tol, 1e-12, 1e6, (tol.abs() * 0.05).max(1e-6));
            });
        }
        GeomSelector::Box { min, max } => {
            f3_edit(ui, "min", min);
            f3_edit(ui, "max", max);
        }
        GeomSelector::Sphere { center, radius } => {
            f3_edit(ui, "center", center);
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("radius").small());
                numfield::bounded_sci(ui, radius, 1e-9, 1e6, (radius.abs() * 0.02).max(1e-4));
            });
        }
        GeomSelector::Paint { pts, radius } => {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(format!("{} paint pts, radius", pts.len())).small());
                numfield::bounded_sci(ui, radius, 1e-9, 1e6, (radius.abs() * 0.02).max(1e-4));
            });
        }
        GeomSelector::Nearest { point } => f3_edit(ui, "point", point),
        GeomSelector::Region { name } => {
            if regions.is_empty() {
                ui.text_edit_singleline(name);
            } else {
                egui::ComboBox::from_id_salt(("sel_reg", name.as_str()))
                    .selected_text(name.as_str())
                    .show_ui(ui, |ui| {
                        for r in regions {
                            ui.selectable_value(name, r.name.clone(), &r.name);
                        }
                    });
            }
        }
        GeomSelector::All => {}
    }
}

// =================================================================================================
// Stage 1 (`1. Sketch & CAD` + Prep) and Stage 2 (`2. Assembly, Joints & Materials`)
// =================================================================================================

fn quat_rotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [w, qx, qy, qz] = q;
    let tx = 2.0 * (qy * v[2] - qz * v[1]);
    let ty = 2.0 * (qz * v[0] - qx * v[2]);
    let tz = 2.0 * (qx * v[1] - qy * v[0]);
    [
        v[0] + w * tx + (qy * tz - qz * ty),
        v[1] + w * ty + (qz * tx - qx * tz),
        v[2] + w * tz + (qx * ty - qy * tx),
    ]
}

fn transform_point(tf: &omp_cad::Transform3D, p: [f64; 3]) -> [f64; 3] {
    let r = quat_rotate(tf.quat, p);
    [r[0] + tf.pos[0], r[1] + tf.pos[1], r[2] + tf.pos[2]]
}

fn eval_assembly_solids(asm: &omp_cad::AssemblyAsset) -> BTreeMap<String, omp_cad::EvaluatedSolid> {
    let mut map = BTreeMap::new();
    for p in &asm.parts {
        if let Ok(s) = omp_cad::evaluate_part(p, &BTreeMap::new()) {
            map.insert(p.id.clone(), s);
        }
    }
    map
}

fn asm_mesh_cache_key(
    ai: usize,
    asm: &omp_cad::AssemblyAsset,
    eval_cache: &BTreeMap<String, omp_cad::EvaluatedSolid>,
    materials: &[omp::materials::MaterialDef],
) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    ai.hash(&mut h);
    asm.instances.len().hash(&mut h);
    for inst in &asm.instances {
        inst.id.hash(&mut h);
        inst.part_id.hash(&mut h);
        inst.fixed.hash(&mut h);
        inst.material_override.hash(&mut h);
        for x in inst.transform.pos.iter().chain(inst.transform.quat.iter()) {
            x.to_bits().hash(&mut h);
        }
        if let Some(p) = asm.part(&inst.part_id) {
            p.material_id.hash(&mut h);
        }
        if let Some(s) = eval_cache.get(&inst.part_id) {
            (s.verts.as_ptr() as usize).hash(&mut h);
            s.verts.len().hash(&mut h);
            s.tris.len().hash(&mut h);
        }
    }
    materials.len().hash(&mut h);
    for m in materials {
        m.id.hash(&mut h);
        m.color.hash(&mut h);
    }
    h.finish()
}

fn stage2_assembly_materials_ui(ui: &mut egui::Ui, d: &mut Doc, out: &mut EditorOut) {
    let dark = ui.visuals().dark_mode;
    let mat_rows: Vec<solidcraft_ui::CachedMaterialRow> = solidcraft_ui::cached_material_rows(
        &d.project,
        &mut d.geom_editor.solidcraft.mat_cache_key,
        &mut d.geom_editor.solidcraft.mat_cache,
    )
    .to_vec();

    egui::Panel::left("cad_stage2_panel")
        .default_size(420.0)
        .min_size(320.0)
        .resizable(true)
        .show(ui, |ui| {
            egui::ScrollArea::vertical().id_salt("cad_stage2_scroll").show(ui, |ui| {
                ui.label(RichText::new("Stage 2 · Multi-Part Assembly, Joints & Materials").strong());
                ui.horizontal_wrapped(|ui| {
                    if ui.button("+ New Assembly").clicked() {
                        let idx = d.project.assemblies.len() + 1;
                        d.project.assemblies.push(omp_cad::AssemblyAsset::new(format!("Assembly {idx}")));
                        d.geom_editor.cad.selected_asm = d.project.assemblies.len() - 1;
                        d.geom_editor.cad.asm_eval_cache.clear();
                        d.geom_editor.cad.asm_mesh_cache = None;
                        out.changed = true;
                        out.discrete_commit = true;
                    }
                    if ui
                        .button("Import URDF / 3MF / STL / OBJ…")
                        .on_hover_text("Import a robot/mechanism URDF, 3MF assembly, or STL/OBJ mesh into Project::assemblies")
                        .clicked()
                        && let Some(path) = rfd::FileDialog::new()
                            .add_filter("CAD / Assembly", &["urdf", "xml", "3mf", "stl", "obj"])
                            .pick_file()
                    {
                        let ext = path
                            .extension()
                            .map(|e| e.to_string_lossy().to_lowercase())
                            .unwrap_or_default();
                        let stem = path
                            .file_stem()
                            .map(|s| s.to_string_lossy().to_string())
                            .unwrap_or_else(|| "imported".into());
                        let res: Result<omp_cad::AssemblyAsset, String> = match ext.as_str() {
                            "urdf" | "xml" => std::fs::read_to_string(&path)
                                .map_err(|e| e.to_string())
                                .and_then(|txt| omp_cad::import_urdf(&txt)),
                            "3mf" => std::fs::read(&path)
                                .map_err(|e| e.to_string())
                                .and_then(|bytes| omp_cad::import_3mf(&bytes)),
                            "stl" => std::fs::read(&path)
                                .map_err(|e| e.to_string())
                                .and_then(|bytes| omp_cad::import_stl(&bytes))
                                .map(|solid| {
                                    let mut asm = omp_cad::AssemblyAsset::new(stem.clone());
                                    let mut part = omp_cad::CadPart::new("stl_1", stem.clone());
                                    part.add_feature(
                                        "Imported STL",
                                        omp_cad::CadFeatureKind::ImportedMesh {
                                            verts: solid.verts,
                                            tris: solid.tris,
                                            tag: stem.clone(),
                                            face_ids: Vec::new(),
                                        },
                                    );
                                    asm.parts.push(part);
                                    asm.instances.push(omp_cad::PartInstance {
                                        id: "inst_1".into(),
                                        name: stem,
                                        part_id: "stl_1".into(),
                                        transform: omp_cad::Transform3D::identity(),
                                        fixed: false,
                                        material_override: None,
                                        physics_role: omp_cad::PhysicsRole::RigidBody,
                                    });
                                    asm
                                }),
                            "obj" => std::fs::read_to_string(&path)
                                .map_err(|e| e.to_string())
                                .and_then(|txt| omp_cad::import_obj(&txt))
                                .map(|solid| {
                                    let mut asm = omp_cad::AssemblyAsset::new(stem.clone());
                                    let mut part = omp_cad::CadPart::new("obj_1", stem.clone());
                                    part.add_feature(
                                        "Imported OBJ",
                                        omp_cad::CadFeatureKind::ImportedMesh {
                                            verts: solid.verts,
                                            tris: solid.tris,
                                            tag: stem.clone(),
                                            face_ids: Vec::new(),
                                        },
                                    );
                                    asm.parts.push(part);
                                    asm.instances.push(omp_cad::PartInstance {
                                        id: "inst_1".into(),
                                        name: stem,
                                        part_id: "obj_1".into(),
                                        transform: omp_cad::Transform3D::identity(),
                                        fixed: false,
                                        material_override: None,
                                        physics_role: omp_cad::PhysicsRole::RigidBody,
                                    });
                                    asm
                                }),
                            _ => Err(format!("unsupported extension '.{ext}'")),
                        };
                        match res {
                            Ok(asm) => {
                                d.geom_editor.cad.asm_status = format!(
                                    "Imported '{}' ({} parts, {} instances, {} joints)",
                                    asm.name,
                                    asm.parts.len(),
                                    asm.instances.len(),
                                    asm.joints.len()
                                );
                                d.geom_editor.cad.asm_eval_cache = eval_assembly_solids(&asm);
                                d.geom_editor.cad.asm_mesh_cache = None;
                                d.project.assemblies.push(asm);
                                d.geom_editor.cad.selected_asm = d.project.assemblies.len() - 1;
                                d.geom_editor.cad.interference.clear();
                                d.geom_editor.cad.mate_report = None;
                                d.geom_editor.view3d.fitted = false;
                                out.changed = true;
                                out.discrete_commit = true;
                            }
                            Err(e) => d.geom_editor.cad.asm_status = format!("Import failed: {e}"),
                        }
                    }
                });

                if !d.geom_editor.cad.asm_status.is_empty() {
                    ui.label(RichText::new(&d.geom_editor.cad.asm_status).small().color(theme::accent(dark)));
                }

                if d.project.assemblies.is_empty() {
                    ui.add_space(6.0);
                    ui.label(RichText::new("No assemblies yet. Click '+ New Assembly', 'Import URDF / 3MF / STL / OBJ…', or send a part from Stage 1.").small().weak());
                    return;
                }

                let ai = d.geom_editor.cad.selected_asm.min(d.project.assemblies.len() - 1);
                d.geom_editor.cad.selected_asm = ai;

                ui.horizontal_wrapped(|ui| {
                    for (i, a) in d.project.assemblies.iter().enumerate() {
                        if ui.selectable_label(ai == i, &a.name).clicked() {
                            d.geom_editor.cad.selected_asm = i;
                            d.geom_editor.cad.asm_eval_cache = eval_assembly_solids(a);
                            d.geom_editor.cad.asm_mesh_cache = None;
                            d.geom_editor.cad.interference.clear();
                            d.geom_editor.cad.mate_report = None;
                            d.geom_editor.view3d.fitted = false;
                        }
                    }
                });

                ui.separator();
                let mut run_interference = false;
                let mut run_migrate = false;
                let accent_bg = theme::solid_accent_bg(dark);
                let accent_fg = theme::on_solid(accent_bg);
                ui.horizontal_wrapped(|ui| {
                    if ui.button("Interference Check").clicked() {
                        run_interference = true;
                    }
                    if ui.button("Mate Migration Wizard").clicked() {
                        run_migrate = true;
                    }
                    if ui
                        .add(
                            egui::Button::new(RichText::new("Convert to OMP Model").color(accent_fg).strong())
                                .fill(accent_bg),
                        )
                        .on_hover_text("Convert assembly into wired Rigid Body, Ground, and Joint components on the OMP Model Map")
                        .clicked()
                    {
                        d.geom_editor.cad.confirm_convert = true;
                    }
                });

                if run_interference {
                    let solids = eval_assembly_solids(&d.project.assemblies[ai]);
                    let pairs = omp_cad::measure_interference(&d.project.assemblies[ai], &solids);
                    let n_hit = pairs.iter().filter(|p| p.intersects).count();
                    d.geom_editor.cad.asm_status = format!("Interference check: {n_hit} colliding pair(s) / {} checked", pairs.len());
                    d.geom_editor.cad.asm_eval_cache = solids;
                    d.geom_editor.cad.asm_mesh_cache = None;
                    d.geom_editor.cad.interference = pairs;
                }
                if run_migrate {
                    let rep = omp_cad::migrate_joints(&d.project.assemblies[ai]);
                    d.geom_editor.cad.asm_status = format!(
                        "Mate Migration: Grübler DOF M = {} ({} constraints, over-constrained = {})",
                        rep.grubler_dof, rep.total_constraints, rep.over_constrained
                    );
                    d.geom_editor.cad.mate_report = Some(rep);
                }

                // ---- Assembly Tree: Instances & Searchable Material Assignment ----
                ui.separator();
                let mut adopt_mat_ids: Vec<String> = Vec::new();
                let asm = &mut d.project.assemblies[ai];
                let border_col = theme::border_default(dark);
                egui::CollapsingHeader::new(RichText::new(format!("Part Instances ({})", asm.instances.len())).strong())
                    .id_salt(("cad_s2_insts", ai))
                    .default_open(true)
                    .show(ui, |ui| {
                        for (ii, inst) in asm.instances.iter_mut().enumerate() {
                            egui::Frame::group(ui.style()).show(ui, |ui| {
                                ui.horizontal_wrapped(|ui| {
                                    let sel = d.geom_editor.cad.selected_inst == Some(ii);
                                    if ui.selectable_label(sel, RichText::new(&inst.name).strong()).clicked() {
                                        d.geom_editor.cad.selected_inst = Some(ii);
                                    }
                                    if ui.checkbox(&mut inst.fixed, "fixed").changed() {
                                        out.changed = true;
                                    }
                                    let role_lbl = |r: omp_cad::PhysicsRole| match r {
                                        omp_cad::PhysicsRole::RigidBody => "RigidBody",
                                        omp_cad::PhysicsRole::FeSolid => "FeSolid",
                                        omp_cad::PhysicsRole::FeShell => "FeShell",
                                        omp_cad::PhysicsRole::ThermalSolid => "ThermalSolid",
                                        omp_cad::PhysicsRole::CfdSolid => "CfdSolid",
                                        omp_cad::PhysicsRole::CfdFluid => "CfdFluid",
                                        omp_cad::PhysicsRole::Ignore => "Ignore",
                                    };
                                    let prev_r = inst.physics_role;
                                    egui::ComboBox::from_id_salt(("cad_s2_role", ai, ii))
                                        .selected_text(role_lbl(inst.physics_role))
                                        .width(92.0)
                                        .show_ui(ui, |ui| {
                                            for r in [
                                                omp_cad::PhysicsRole::RigidBody,
                                                omp_cad::PhysicsRole::FeSolid,
                                                omp_cad::PhysicsRole::FeShell,
                                                omp_cad::PhysicsRole::ThermalSolid,
                                                omp_cad::PhysicsRole::CfdSolid,
                                                omp_cad::PhysicsRole::CfdFluid,
                                                omp_cad::PhysicsRole::Ignore,
                                            ] {
                                                ui.selectable_value(&mut inst.physics_role, r, role_lbl(r));
                                            }
                                        });
                                    if inst.physics_role != prev_r {
                                        out.changed = true;
                                    }
                                });
                                ui.horizontal_wrapped(|ui| {
                                    ui.label(RichText::new("Material").small().weak());
                                    let cur_mat_label = inst
                                        .material_override
                                        .as_deref()
                                        .and_then(|id| mat_rows.iter().find(|r| r.id == id).map(|r| r.name.as_str()).or(Some(id)))
                                        .unwrap_or("Unassigned (7850 kg/m³)")
                                        .to_owned();
                                    ui.menu_button(cur_mat_label, |ui| {
                                        ui.set_min_width(240.0);
                                        viewkit::search_box(
                                            ui,
                                            egui::Id::unique(("cad_s2_mat_search", ai, ii)),
                                            &mut d.geom_editor.cad.mat_filter,
                                            "Search materials…",
                                            None,
                                        );
                                        let q = d.geom_editor.cad.mat_filter.trim().to_ascii_lowercase();
                                        if ui.selectable_label(inst.material_override.is_none(), "Unassigned (7850 kg/m³)").clicked() {
                                            inst.material_override = None;
                                            out.changed = true;
                                            ui.close();
                                        }
                                        ui.separator();
                                        egui::ScrollArea::vertical()
                                            .id_salt(("cad_s2_mat_scroll", ai, ii))
                                            .max_height(220.0)
                                            .show(ui, |ui| {
                                                for row in &mat_rows {
                                                    if !q.is_empty()
                                                        && !row.name.to_ascii_lowercase().contains(&q)
                                                        && !row.id.to_ascii_lowercase().contains(&q)
                                                    {
                                                        continue;
                                                    }
                                                    let on = inst.material_override.as_deref() == Some(row.id.as_str());
                                                    let mut clicked = false;
                                                    ui.horizontal(|ui| {
                                                        let (sr, _) = ui.allocate_exact_size(vec2(11.0, 11.0), Sense::hover());
                                                        ui.painter().rect_filled(sr, 2.0, row.swatch);
                                                        ui.painter().rect_stroke(sr, 2.0, Stroke::new(1.0, border_col), StrokeKind::Inside);
                                                        let tag = if row.is_project {
                                                            " [Proj]".to_string()
                                                        } else {
                                                            row.package.as_ref().map(|p| format!(" [{p}]")).unwrap_or_default()
                                                        };
                                                        if ui.selectable_label(on, format!("{}{tag} · {:.0} kg/m³", row.name, row.rho)).clicked() {
                                                            clicked = true;
                                                        }
                                                    });
                                                    if clicked {
                                                        inst.material_override = Some(row.id.clone());
                                                        if !row.is_project {
                                                            adopt_mat_ids.push(row.id.clone());
                                                        }
                                                        out.changed = true;
                                                        ui.close();
                                                    }
                                                }
                                            });
                                    });
                                });
                            });
                        }
                    });
                for mid in adopt_mat_ids {
                    omp::materials::adopt_package_material(&mut d.project.materials, &mut d.project.tables, &mid);
                }
                let asm = &mut d.project.assemblies[ai];

                // ---- Assembly Joints / Mates ----
                ui.separator();
                egui::CollapsingHeader::new(RichText::new(format!("Joints / Mates ({})", asm.joints.len())).strong())
                    .id_salt(("cad_s2_joints", ai))
                    .default_open(true)
                    .show(ui, |ui| {
                        if !asm.instances.is_empty() {
                            let n_inst = asm.instances.len();
                            d.geom_editor.cad.new_joint_a = d.geom_editor.cad.new_joint_a.min(n_inst); // 0 = Ground
                            d.geom_editor.cad.new_joint_b = d.geom_editor.cad.new_joint_b.min(n_inst - 1);
                            ui.horizontal_wrapped(|ui| {
                                let a_lbl = if d.geom_editor.cad.new_joint_a == 0 {
                                    "Ground"
                                } else {
                                    &asm.instances[d.geom_editor.cad.new_joint_a - 1].name
                                };
                                egui::ComboBox::from_id_salt("cad_s2_ja")
                                    .selected_text(a_lbl)
                                    .width(85.0)
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(&mut d.geom_editor.cad.new_joint_a, 0, "Ground");
                                        for (i, inst) in asm.instances.iter().enumerate() {
                                            ui.selectable_value(&mut d.geom_editor.cad.new_joint_a, i + 1, &inst.name);
                                        }
                                    });
                                ui.label("→");
                                egui::ComboBox::from_id_salt("cad_s2_jb")
                                    .selected_text(&asm.instances[d.geom_editor.cad.new_joint_b].name)
                                    .width(85.0)
                                    .show_ui(ui, |ui| {
                                        for (i, inst) in asm.instances.iter().enumerate() {
                                            ui.selectable_value(&mut d.geom_editor.cad.new_joint_b, i, &inst.name);
                                        }
                                    });
                                let add_joint = |asm: &mut omp_cad::AssemblyAsset, kind: omp_cad::JointKind, tag: &str, ja: usize, jb: usize| {
                                    let jn = asm.joints.len() + 1;
                                    let part_a = if ja == 0 { None } else { Some(asm.instances[ja - 1].id.clone()) };
                                    let part_b = asm.instances[jb].id.clone();
                                    let origin = asm.instances[jb].transform.pos;
                                    asm.joints.push(omp_cad::AssemblyJoint {
                                        id: format!("joint_{jn}"),
                                        name: format!("{tag}_{jn}"),
                                        kind,
                                        part_a,
                                        part_b,
                                        frame_origin: origin,
                                        axis: [0.0, 0.0, 1.0],
                                        axis_b: None,
                                        limits: None,
                                        motor: None,
                                        offset_param: None,
                                        source_mate: format!("GUI {tag}"),
                                    });
                                };
                                if ui.small_button("+ Revolute").clicked() {
                                    add_joint(asm, omp_cad::JointKind::Revolute, "Revolute", d.geom_editor.cad.new_joint_a, d.geom_editor.cad.new_joint_b);
                                    out.changed = true;
                                }
                                if ui.small_button("+ Prismatic").clicked() {
                                    add_joint(asm, omp_cad::JointKind::Prismatic, "Prismatic", d.geom_editor.cad.new_joint_a, d.geom_editor.cad.new_joint_b);
                                    out.changed = true;
                                }
                                if ui.small_button("+ Fixed").clicked() {
                                    add_joint(asm, omp_cad::JointKind::Fixed, "Fixed", d.geom_editor.cad.new_joint_a, d.geom_editor.cad.new_joint_b);
                                    out.changed = true;
                                }
                            });
                        }
                        let mut rm_j: Option<usize> = None;
                        for (ji, j) in asm.joints.iter().enumerate() {
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!(
                                        "{} ({}) : {} → {}",
                                        j.name,
                                        j.kind.omp_kind(),
                                        j.part_a.as_deref().unwrap_or("Ground"),
                                        j.part_b
                                    ))
                                    .small(),
                                );
                                if ui.small_button("×").clicked() {
                                    rm_j = Some(ji);
                                }
                            });
                        }
                        if let Some(rm) = rm_j {
                            asm.joints.remove(rm);
                            out.changed = true;
                        }
                    });
            });
        });

    // Unified "Convert to OMP Model" modal for Stage 2
    if d.geom_editor.cad.confirm_convert && !d.project.assemblies.is_empty() {
        let ai = d.geom_editor.cad.selected_asm.min(d.project.assemblies.len() - 1);
        let asm = &d.project.assemblies[ai];
        let n_bodies = asm
            .instances
            .iter()
            .filter(|i| i.physics_role != omp_cad::PhysicsRole::Ignore)
            .count();
        let n_joints = asm.joints.len();
        let n_motors = asm.joints.iter().filter(|j| j.motor.is_some()).count();
        let asm_name = asm.name.clone();
        if let Some(choice) = solidcraft_ui::show_unified_convert_modal(
            ui.ctx(),
            "stage2",
            &asm_name,
            n_bodies,
            n_joints,
            n_motors,
            &d.project,
            &mut d.geom_editor.cad.convert_mode,
        ) {
            d.geom_editor.cad.confirm_convert = false;
            if let Some(mode) = choice {
                let asm_clone = d.project.assemblies[ai].clone();
                match solidcraft_ui::apply_assembly_conversion(
                    &asm_clone,
                    &mut d.project,
                    mode,
                    &mut d.geom_editor.selected_asset,
                ) {
                    Ok(msg) => {
                        d.geom_editor.cad.asm_status = msg.clone();
                        d.messages.push((false, msg));
                        out.changed = true;
                        out.discrete_commit = true;
                    }
                    Err(e) => {
                        let msg = format!("Convert to OMP Model failed: {e}");
                        d.geom_editor.cad.asm_status = msg.clone();
                        d.messages.push((true, msg));
                    }
                }
            }
        }
    }

    // Right central panel: 3D assembly preview (cached transformed meshes) + Interference & Mate Migration Wizard diagnostics
    egui::CentralPanel::default().show(ui, |ui| {
        if !d.project.assemblies.is_empty() {
            let ai = d.geom_editor.cad.selected_asm.min(d.project.assemblies.len() - 1);
            if d.geom_editor.cad.asm_eval_cache.is_empty() && !d.project.assemblies[ai].parts.is_empty() {
                d.geom_editor.cad.asm_eval_cache = eval_assembly_solids(&d.project.assemblies[ai]);
                d.geom_editor.cad.asm_mesh_cache = None;
            }
            let asm = &d.project.assemblies[ai];
            let cache_k = asm_mesh_cache_key(ai, asm, &d.geom_editor.cad.asm_eval_cache, &d.project.materials);
            if d.geom_editor.cad.asm_mesh_cache.as_ref().is_none_or(|c| c.key != cache_k) {
                let mut surfaces = Vec::new();
                let mut bmin = [f64::INFINITY; 3];
                let mut bmax = [f64::NEG_INFINITY; 3];
                for inst in &asm.instances {
                    let Some(solid) = d.geom_editor.cad.asm_eval_cache.get(&inst.part_id) else { continue };
                    if solid.verts.is_empty() || solid.tris.is_empty() {
                        continue;
                    }
                    let mat_key = inst
                        .material_override
                        .as_deref()
                        .or_else(|| asm.part(&inst.part_id).and_then(|p| p.material_id.as_deref()));
                    let mat_col = mat_key
                        .map(|k| resolve_material_tint(&d.project.materials, k))
                        .unwrap_or(if inst.fixed {
                            Color32::from_rgb(130, 140, 155)
                        } else {
                            Color32::from_rgb(110, 165, 225)
                        });
                    let verts: Vec<[f64; 3]> = solid
                        .verts
                        .iter()
                        .map(|&p| {
                            let q = transform_point(&inst.transform, p);
                            for k in 0..3 {
                                bmin[k] = bmin[k].min(q[k]);
                                bmax[k] = bmax[k].max(q[k]);
                            }
                            q
                        })
                        .collect();
                    let cols = vec![mat_col; verts.len()];
                    surfaces.push((verts, solid.tris.clone(), cols, true));
                }
                let bounds = bmin[0].is_finite().then_some((bmin, bmax));
                d.geom_editor.cad.asm_mesh_cache = Some(AsmMeshCache {
                    key: cache_k,
                    surfaces,
                    bounds,
                });
            }
            let (mut surfaces, bounds) = match d.geom_editor.cad.asm_mesh_cache.as_ref() {
                Some(c) => (c.surfaces.clone(), c.bounds),
                None => (Vec::new(), None),
            };
            let active_preview = d.geom_editor.show_model_preview.then_some(d.preview.as_ref()).flatten();
            let mut lines3d = Vec::new();
            if let Some(p) = active_preview {
                append_model_preview_cfd(p, dark, &mut lines3d, &mut surfaces);
            }
            let nav_bounds = if active_preview.is_some() {
                union_bounds(bounds, d.geom_editor.preview_bounds)
            } else {
                bounds
            };
            let has_preview_geom = active_preview.is_some_and(|p| !p.visuals.is_empty() || !p.cfd.edges.is_empty());
            let has_reports = !d.geom_editor.cad.interference.is_empty() || d.geom_editor.cad.mate_report.is_some();
            let vp_h = if has_reports {
                (ui.available_height() * 0.52).max(200.0)
            } else {
                ui.available_height().max(220.0)
            };
            ui.allocate_ui(vec2(ui.available_width(), vp_h), |ui| {
                if !surfaces.is_empty() || has_preview_geom {
                    let empty_snap = Snapshot::default();
                    let (vis_slice, snap_ref) = if let Some(p) = active_preview {
                        (p.visuals.as_slice(), &p.snap)
                    } else {
                        (&[][..], &empty_snap)
                    };
                    let opts = DrawOpts {
                        surfaces,
                        lines3d,
                        bounds: nav_bounds,
                        hint: Some("drag: orbit · scroll: zoom".into()),
                        ..Default::default()
                    };
                    d.geom_editor.view3d.apply_project_materials(&d.project);
                    d.geom_editor.view3d.ext_nav = true;
                    let nav_rect = super::geom_nav::viewport_rect(ui);
                    super::geom_nav::begin(ui, &mut d.geom_editor.view3d, &mut d.geom_editor.solidcraft.nav, nav_rect, nav_bounds, false);
                    d.geom_editor.view3d.show(ui, vis_slice, snap_ref, &opts);
                    super::geom_nav::finish(ui, &mut d.geom_editor.view3d, &mut d.geom_editor.solidcraft.nav, nav_rect, nav_bounds, bounds);
                } else {
                    ui.centered_and_justified(|ui| {
                        ui.label(RichText::new("No evaluated assembly geometry to preview yet.").weak());
                    });
                }
            });

            if has_reports {
                ui.separator();
                egui::ScrollArea::vertical().id_salt("cad_s2_reports").show(ui, |ui| {
                    if let Some(rep) = &d.geom_editor.cad.mate_report {
                        ui.label(RichText::new("Mate Migration Wizard & Grübler–Kutzbach Mobility").strong());
                        let dof_col = if rep.over_constrained {
                            theme::error(dark)
                        } else if rep.grubler_dof == 0 {
                            theme::warn(dark)
                        } else {
                            theme::success(dark)
                        };
                        ui.colored_label(
                            dof_col,
                            format!(
                                "Grübler DOF M = {} · {} moving, {} fixed · {} constraints{}",
                                rep.grubler_dof,
                                rep.moving_bodies,
                                rep.fixed_bodies,
                                rep.total_constraints,
                                if rep.over_constrained { " · OVER-CONSTRAINED" } else { "" }
                            ),
                        );
                        for w in &rep.warnings {
                            ui.colored_label(theme::warn(dark), RichText::new(format!("⚠ {w}")).small());
                        }
                        for sug in &rep.suggestions {
                            ui.label(RichText::new(format!("💡 {}: {}", sug.issue, sug.suggestion)).small());
                        }
                        if !rep.mappings.is_empty() {
                            egui::Grid::new("cad_s2_mate_grid").striped(true).spacing([10.0, 3.0]).show(ui, |ui| {
                                ui.label(RichText::new("Joint").strong().small());
                                ui.label(RichText::new("OMP Kind").strong().small());
                                ui.label(RichText::new("DOF Removed").strong().small());
                                ui.label(RichText::new("Motor").strong().small());
                                ui.end_row();
                                for m in &rep.mappings {
                                    ui.label(RichText::new(&m.joint_id).small().monospace());
                                    ui.label(RichText::new(m.omp_kind).small().monospace());
                                    ui.label(RichText::new(m.dof_removed.to_string()).small());
                                    ui.label(RichText::new(m.extra_motor_kind.unwrap_or("—")).small());
                                    ui.end_row();
                                }
                            });
                        }
                        ui.add_space(6.0);
                    }
                    if !d.geom_editor.cad.interference.is_empty() {
                        ui.label(RichText::new("Interference & Clearance Report").strong());
                        egui::Grid::new("cad_s2_interf_grid").striped(true).spacing([10.0, 3.0]).show(ui, |ui| {
                            ui.label(RichText::new("Pair").strong().small());
                            ui.label(RichText::new("Status").strong().small());
                            ui.label(RichText::new("Clearance / Depth [m]").strong().small());
                            ui.end_row();
                            for p in &d.geom_editor.cad.interference {
                                ui.label(RichText::new(format!("{} ↔ {}", p.instance_a, p.instance_b)).small());
                                if p.intersects {
                                    ui.colored_label(
                                        theme::error(dark),
                                        RichText::new(format!("COLLISION ({} tris)", p.intersecting_tri_pairs)).small(),
                                    );
                                    ui.label(RichText::new(format!("depth {:.4e} m", p.penetration_depth)).small().monospace());
                                } else {
                                    ui.colored_label(theme::success(dark), RichText::new("Clear").small());
                                    ui.label(RichText::new(format!("gap {:.4e} m", p.min_clearance)).small().monospace());
                                }
                                ui.end_row();
                            }
                        });
                    }
                });
            }
        } else {
            ui.centered_and_justified(|ui| {
                ui.label(RichText::new("Create or import an assembly on the left to inspect parts, assign materials, check interference, and migrate joints.").weak());
            });
        }
    });
}
