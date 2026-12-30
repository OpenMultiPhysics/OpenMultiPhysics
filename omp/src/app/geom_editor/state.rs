//! Pure Geometry Editor state, caches, background eval/mesh jobs, hashing, and asset helpers.

use crate::app::cad_workspace::{CadUiState, ConvertMode};
use crate::app::geom_nav::NavState;
use crate::app::viewkit::Severity;
use crate::app::render_export::RenderExport;
use crate::app::view3d::{Field, View3D};
use eframe::egui::{self, Color32};
use omp::assemble::Visual;
use omp::fe::select::{DEFAULT_CREASE_ANGLE, DEFAULT_TANGENT_ANGLE};
use omp::fe::{ElemShape, Mesh, Plane};
use omp::geom::eval::{EvalOutcome, eval_asset_cached};
use omp::geom::mesh::{
    ResolvedInterface, compute_mesh_quality, mesh_asset_ready_with_assets, mesh_asset_with_assets, record_node_override,
};
use omp::geom::watch::{GeomWatchState, WatchReloadEvent};
use omp::geom::{
    BoolOpOrMod, ExtrudeTarget, GeomDim, GeomFeature, GeomOp, GeomSelector, GeometryAsset, ImportSource,
    MeshBackendOverride, MeshPreset, MeshQuality, MeshSpec, ParamEnv, ParamNum, sha256_hex, v2_num, v3_num,
};
use omp::geom2d::Seg;
use omp::model::{GeometryUsage, Project};
use omp::run::Snapshot;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::time::{Duration, Instant};

/// Top-level 4-stage workflow in the unified Geometry workspace (Design, Physics Setup,
/// Interfaces and Regions, Mesh).
#[derive(Clone, Copy, PartialEq, Eq, Default)]
pub enum GeomEditorStage {
    /// Design stage: embedded parametric 3D CAD and constraint sketching.
    #[default]
    SketchCad,
    /// Physics Setup stage: materials, physics roles, joints, simulation prep, and model conversion.
    AssemblyMaterials,
    /// Interfaces and Regions stage: named boundary interfaces, geometry regions, and face/edge/point selection.
    InterfacesRegions,
    /// Mesh stage: FE meshing, sizing, refinement, and quality diagnostics.
    MeshingInterfaces,
}

/// Active focus target selected in the unified floating Model Tree switcher.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum GeomViewTarget {
    /// A `GeometryAsset` (1D, 2D, or 3D) or active SolidCraft CAD part.
    #[default]
    Asset,
    /// A standalone multi-part `AssemblyAsset` (`project.assemblies[cad.selected_asm]`).
    Assembly,
}

pub(crate) struct AsmMeshCache {
    pub(super) key: u64,
    pub(super) surfaces: Vec<(Vec<[f64; 3]>, Vec<[u32; 3]>, Vec<Color32>, bool)>,
    pub(super) bounds: Option<([f64; 3], [f64; 3])>,
}

/// Workspace state for Stage 2 (`2. Assembly, Joints & Materials`).
pub struct CadWorkspaceState {
    pub selected_asm: usize,
    pub selected_inst: Option<usize>,
    pub asm_eval_cache: BTreeMap<String, omp_cad::EvaluatedSolid>,
    pub interference: Vec<omp_cad::InterferencePair>,
    pub mate_report: Option<omp_cad::MateMigrationReport>,
    pub new_joint_a: usize,
    pub new_joint_b: usize,
    pub mat_filter: String,
    pub confirm_convert: bool,
    pub convert_mode: ConvertMode,
    pub(crate) asm_mesh_cache: Option<AsmMeshCache>,
}

impl Default for CadWorkspaceState {
    fn default() -> Self {
        Self {
            selected_asm: 0,
            selected_inst: None,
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

impl CadWorkspaceState {
    pub(crate) fn clear_asm_cache(&mut self) {
        self.asm_eval_cache.clear();
        self.asm_mesh_cache = None;
    }
}

/// Section plane through the mesh view: what lies beyond it along the axis is hidden.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) struct SectionCut {
    pub on: bool,
    /// 0 = X, 1 = Y, 2 = Z
    pub axis: usize,
    /// position of the plane within the bounds, 0 to 1
    pub pos: f32,
}

impl Default for SectionCut {
    fn default() -> Self {
        Self { on: false, axis: 0, pos: 0.5 }
    }
}

impl SectionCut {
    /// Whether a point of a part with bounds `lo`..`hi` stays visible.
    pub fn keeps(&self, p: [f64; 3], lo: [f64; 3], hi: [f64; 3]) -> bool {
        let k = self.axis.min(2);
        !self.on || p[k] <= lo[k] + (hi[k] - lo[k]) * self.pos as f64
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

pub(super) type EvalJobHandle = (u64, Instant, Receiver<Result<Arc<EvalOutcome>, String>>, Arc<AtomicBool>);
pub(super) type MeshJobHandle = (String, Instant, Receiver<Result<Arc<Mesh>, String>>, Arc<AtomicBool>);

pub(super) enum ImportTarget {
    NewAsset { path: PathBuf, embed: bool, scale: f64 },
    ReloadFeature { asset_id: u32, feat_id: u32, path: PathBuf, embed: bool },
}

/// Unit selected when importing unitless files (`STL`, `OBJ`, `PLY`, `DXF`, `CSV`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum ImportUnit {
    #[default]
    Mm,
    Cm,
    M,
    In,
}

impl ImportUnit {
    pub(crate) const ALL: [ImportUnit; 4] = [ImportUnit::Mm, ImportUnit::Cm, ImportUnit::M, ImportUnit::In];

    pub(crate) fn label(self) -> &'static str {
        match self {
            ImportUnit::Mm => "Millimetres (mm)",
            ImportUnit::Cm => "Centimetres (cm)",
            ImportUnit::M => "Metres (m)",
            ImportUnit::In => "Inches (in)",
        }
    }

    pub(crate) fn short_name(self) -> &'static str {
        match self {
            ImportUnit::Mm => "mm",
            ImportUnit::Cm => "cm",
            ImportUnit::M => "m",
            ImportUnit::In => "in",
        }
    }

    /// Factor converting file coordinates in `self` to SI metres.
    pub(crate) fn scale_to_m(self) -> f64 {
        match self {
            ImportUnit::Mm => 0.001,
            ImportUnit::Cm => 0.01,
            ImportUnit::M => 1.0,
            ImportUnit::In => 0.0254,
        }
    }

    /// Factor converting file coordinates in `self` to SolidCraft millimetres.
    pub(crate) fn scale_to_mm(self) -> f64 {
        match self {
            ImportUnit::Mm => 1.0,
            ImportUnit::Cm => 10.0,
            ImportUnit::M => 1000.0,
            ImportUnit::In => 25.4,
        }
    }
}

/// Destination for a pending unit-scale import prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ImportDest {
    /// Import into the active CAD document via `file.insert_mesh` (with `units`).
    CadMesh,
    /// Import DXF into the active CAD document via `sketch.insert_dxf` (with `scale` to mm).
    CadDxf,
    /// Import as a standalone `GeometryAsset` (with `src.scale` to m).
    GeomAsset,
}

#[derive(Clone, Debug)]
pub(crate) struct PendingUnitImport {
    pub(crate) path: PathBuf,
    pub(crate) unit: ImportUnit,
    pub(crate) dest: ImportDest,
    pub(crate) embed: bool,
}

pub(crate) struct PendingCadDeleteModal {
    pub(crate) doc_id: String,
    pub(crate) name: String,
    pub(crate) linked_geoms: Vec<u32>,
    pub(crate) bound_comps: usize,
    pub(crate) conn_count: usize,
}

pub(super) type ImportJobHandle = (ImportTarget, Receiver<Result<Vec<u8>, String>>);

/// Synthetic component ID for the active FE mesh in the Mesh stage so it never collides with
/// project component IDs (or `BG_ID = u32::MAX - 1`) in `view3d.comp_appearances`.
pub(super) const ACTIVE_MESH_COMP: u32 = u32::MAX - 2;

/// Opacity for ghosted full-model 3D preview geometry overlaid behind the active asset.
pub(super) const MODEL_PREVIEW_OPACITY: f32 = 0.24;

pub(super) struct MeshRenderCache {
    pub(super) mesh_key: String,
    pub(super) asset_name: String,
    pub(super) node_edit: bool,
    pub(super) show_edges: bool,
    pub(super) section: SectionCut,
    pub(super) color: [u8; 3],
    pub(super) snap: Snapshot,
    pub(super) visuals: Vec<Visual>,
    pub(super) pick_points: Vec<([f64; 3], u32)>,
    pub(super) bad_lines: Vec<([f64; 3], [f64; 3], bool)>,
    pub(super) bounds: Option<([f64; 3], [f64; 3])>,
}

pub(super) struct MeshWithModelCache {
    pub(super) mesh_key: String,
    pub(super) asset_name: String,
    pub(super) show_edges: bool,
    pub(super) section: SectionCut,
    pub(super) color: [u8; 3],
    pub(super) preview_rev: u64,
    pub(super) snap: Snapshot,
    pub(super) visuals: Vec<Visual>,
}

pub(super) struct Step1GizmoCache {
    pub(super) key: u64,
    pub(super) hl_faces: Vec<u32>,
    pub(super) hl_edges: Vec<u32>,
    pub(super) hl_verts: Vec<u32>,
    pub(super) lines3d: Vec<([f64; 3], [f64; 3], Color32)>,
    pub(super) points: Vec<([f64; 3], Color32, f32)>,
}

pub(crate) struct PendingDeleteModal {
    pub(crate) asset_id: u32,
    pub(crate) name: String,
    pub(crate) usage: GeometryUsage,
}

pub struct GeomEditorState {
    pub stage: GeomEditorStage,
    pub view_target: GeomViewTarget,
    /// Opens the right-docked CAD feature parameter editor for OMP parametric / imported `GeometryAsset`s.
    pub cad_feature_inspector_open: bool,
    /// Highlight inverted / highly skewed mesh elements in the 3D viewport.
    pub show_bad_elements: bool,
    /// Boxed to keep `GeomEditorState` / `Doc` stack footprint small.
    pub cad: Box<CadWorkspaceState>,
    /// Native embedded SolidCraft editor (`SolveApp` in `embed_editor` mode), lazily created.
    pub embedded_cad: Option<solidcraft_embed_ui::EmbeddedCadEditor>,
    /// Active `CadDocument::id` currently loaded into `embedded_cad`.
    pub embedded_doc_id: Option<String>,
    /// Latest selection snapshot read from `embedded_cad` (or software preview face picking).
    pub last_selection: solidcraft_embed_ui::EmbeddedSelection,
    /// Lean CAD UI state (cached bodies/joints, software preview fallback, material cache, prep).
    pub cad_ui: Box<CadUiState>,
    /// CAD 3D viewport navigation controller shared by software preview, Physics setup, and Mesh.
    pub nav: NavState,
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
    pub(super) preview_ghost_rev: Option<u64>,
    pub(super) preview_ghost_full: bool,
    pub(crate) preview_bounds: Option<([f64; 3], [f64; 3])>,
    pub node_edit: bool,
    pub node_edit_mode: NodeEditMode,
    /// `true` = Add nodes, `false` = Remove nodes.
    pub node_polarity: bool,
    pub brush_radius: f64,
    pub(super) brush_radius_custom: bool,
    pub last_brush_pt: Option<[f64; 3]>,
    pub(super) brush_dirty: bool,
    /// Message waiting to be shown over the viewport, with its severity.
    pub status: Option<(Severity, String)>,
    pub embed_imports: bool,
    pub watch: GeomWatchState,
    pub(super) watch_rev: u64,
    pub(super) watch_toast: Option<(String, bool, Instant)>,
    pub view3d: View3D,
    pub fit_requested: bool,
    /// True while dragging or typing inside the detached Geometry Editor viewport.
    pub interacting: bool,
    // Key memoization: skip recomputing hashes when (geom_rev, watch_rev, selected_asset, active_case) unchanged
    pub(super) key_ctx: Option<(u64, u64, Option<u32>, usize)>,
    pub(super) cached_eval_hash: u64,
    pub(super) cached_mesh_key: String,
    // Debounced background evaluation cache
    pub(super) eval_key: u64,
    pub(super) eval_outcome: Option<Result<Arc<EvalOutcome>, String>>,
    pub(crate) last_good_eval: Option<Arc<EvalOutcome>>,
    pub(super) eval_bounds_key: u64,
    pub(crate) eval_bounds: Option<([f64; 3], [f64; 3])>,
    pub(crate) eval_job: Option<EvalJobHandle>,
    pub(crate) eval_want: Option<(u64, Instant)>,
    pub(crate) eval_immediate: bool,
    // Async import file reader
    pub(super) import_job: Option<ImportJobHandle>,
    // Debounced cancellable mesh worker
    pub(crate) mesh_job: Option<MeshJobHandle>,
    pub(crate) mesh_want: Option<(String, Instant)>,
    pub(crate) mesh_now: bool,
    /// The user asked for a mesh and waits to be told how it went.
    pub(crate) mesh_asked: bool,
    /// Open the advanced meshing options in the next frame.
    pub(crate) open_advanced: bool,
    /// Give the element size field the keyboard in the next frame.
    pub(crate) focus_size: bool,
    /// Open and show the quality histograms in the next frame.
    pub(crate) open_quality: bool,
    /// Interface deleted in this frame, to tell what went with it once its wires are removed.
    pub(crate) removed_iface: Option<String>,
    /// Section plane of the mesh view.
    pub(crate) section: SectionCut,
    pub(super) section_cache: Option<(String, SectionCut, Arc<Mesh>)>,
    /// Geometry that a panel asked to turn into a CAD design.
    pub(crate) edit_in_cad: Option<u32>,
    pub(crate) mesh_failed: Option<(String, String)>,
    pub(crate) last_mesh_key: String,
    pub(crate) last_mesh: Option<Arc<Mesh>>,
    pub(crate) last_quality: Option<MeshQuality>,
    pub(crate) last_report: Option<omp::fe::quality::QualityReport>,
    /// Periodic-pair match results of the current mesh: (mesh pointer, pair count, name -> (pairs, max error) or error).
    pub(super) last_periodic: Option<(usize, usize, Vec<(String, Result<(usize, f64), String>)>)>,
    /// Apply constraints, loads and material of a Nastran / Abaqus deck to the part bound to the imported mesh.
    pub(super) apply_deck: bool,
    pub(crate) resolved_key: u64,
    pub(crate) resolved_ifaces: Vec<ResolvedInterface>,
    pub(super) resolved_err: Option<String>,
    // Viewport caches
    pub(super) mesh_render_cache: Option<MeshRenderCache>,
    pub(super) mesh_with_model_cache: Option<MeshWithModelCache>,
    pub(super) gizmo_cache: Option<Step1GizmoCache>,
    /// Last rendered screen rect of the floating viewport overlay pill (Edges/Vertices/Done picking).
    pub(super) vp_pill_rect: Option<egui::Rect>,
    pub(crate) pending_delete: Option<PendingDeleteModal>,
    pub(crate) pending_cad_delete: Option<PendingCadDeleteModal>,
    pub(crate) pending_unit_import: Option<PendingUnitImport>,
    /// Offline/high-res still render export dialog for Geometry Editor 3D views.
    pub render_export: RenderExport,
    /// Last dark-mode state synced to `solidcraft_embed_ui::theme`.
    pub(crate) last_synced_dark: Option<bool>,
    /// Last `Doc::geom_sub` observed by the embedded Geometry workspace (for two-way sketch/stage sync).
    pub(super) last_geom_sub: Option<crate::app::ribbon::GeomSubView>,
}

impl Default for GeomEditorState {
    fn default() -> Self {
        Self {
            stage: GeomEditorStage::SketchCad,
            view_target: GeomViewTarget::Asset,
            cad_feature_inspector_open: false,
            show_bad_elements: true,
            cad: Box::new(CadWorkspaceState::default()),
            embedded_cad: None,
            embedded_doc_id: None,
            last_selection: Default::default(),
            cad_ui: Box::new(CadUiState::default()),
            nav: NavState::default(),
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
            preview_ghost_full: false,
            preview_bounds: None,
            node_edit: false,
            node_edit_mode: NodeEditMode::Click,
            node_polarity: true,
            brush_radius: 0.02,
            brush_radius_custom: false,
            last_brush_pt: None,
            brush_dirty: false,
            status: None,
            embed_imports: true,
            watch: GeomWatchState::default(),
            watch_rev: 0,
            watch_toast: None,
            view3d: View3D { field: Field::None, show_glyphs: false, ..Default::default() },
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
            open_advanced: false,
            focus_size: false,
            open_quality: false,
            removed_iface: None,
            section: SectionCut::default(),
            section_cache: None,
            edit_in_cad: None,
            mesh_want: None,
            mesh_now: false,
            mesh_asked: false,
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
            gizmo_cache: None,
            vp_pill_rect: None,
            pending_delete: None,
            pending_cad_delete: None,
            pending_unit_import: None,
            render_export: RenderExport::default(),
            last_synced_dark: None,
            last_geom_sub: None,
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
        self.set_status_as(Severity::Info, msg);
    }

    pub fn set_status_as(&mut self, severity: Severity, msg: impl Into<String>) {
        self.status = Some((severity, msg.into()));
    }

    pub fn clear_status(&mut self) {
        self.status = None;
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

    /// Selects geometry asset `id`, aligning `view_target`, `cad_ui.scratch`, and `embedded_doc_id`
    /// with the asset's `cad_source` (or `None` for legacy / 1D / 2D assets), then resets editor caches.
    pub fn select_asset(&mut self, project: &Project, id: u32) {
        self.selected_asset = Some(id);
        self.view_target = GeomViewTarget::Asset;
        self.cad_ui.scratch = false;
        self.embedded_doc_id = project
            .geometry(id)
            .and_then(|g| g.cad_source.as_ref())
            .map(|s| s.doc_id.clone());
        self.reset_for_asset_switch();
    }

    pub fn reset_for_asset_switch(&mut self) {
        self.cancel_eval_jobs();
        self.cancel_mesh_jobs();
        self.selected_feature = Some(0);
        self.selected_iface = None;
        self.last_selection = Default::default();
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
        self.gizmo_cache = None;
    }

    pub fn reconcile_selection(&mut self, project: &Project) {
        if let Some(id) = self.selected_asset
            && project.geometry(id).is_none()
        {
            self.selected_asset = None;
            self.reset_for_asset_switch();
        }
        if self.view_target == GeomViewTarget::Asset
            && self.selected_asset.is_none()
            && let Some(first) = project.geometries.first()
        {
            self.selected_asset = Some(first.id);
            self.reset_for_asset_switch();
        }
        if self.view_target == GeomViewTarget::Assembly && project.assemblies.is_empty() {
            self.view_target = GeomViewTarget::Asset;
        }
        if !project.assemblies.is_empty() && self.cad.selected_asm >= project.assemblies.len() {
            self.cad.selected_asm = project.assemblies.len() - 1;
            self.cad.clear_asm_cache();
        }
    }
}

pub(crate) enum PendingRename {
    Interface { old: String, new: String },
    Region { old: String, new: String },
    Feature { old: String, new: String },
}

pub(crate) enum InspectorAction {
    PromoteInlineProfile { feat_id: u32, features: Vec<GeomFeature> },
    ReloadImport { feat_id: u32, path: PathBuf, embed: bool },
}

pub(crate) struct EditorOut {
    pub(crate) changed: bool,
    pub(crate) discrete_commit: bool,
    pub(crate) select_comp: Option<u32>,
    pub(crate) renames: Vec<PendingRename>,
}

pub(crate) fn add_and_select_asset(project: &mut Project, st: &mut GeomEditorState, mut asset: GeometryAsset) {
    asset.name = project.unique_geometry_name(&asset.name);
    let id = project.add_geometry(asset);
    st.select_asset(project, id);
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
pub const GEOMETRY_IMPORT_EXTS: [&str; 14] =
    ["step", "stp", "iges", "igs", "brep", "brp", "stl", "obj", "dxf", "msh", "inp", "node", "bdf", "nas"];

pub(crate) fn asset_consumers(p: &Project, asset_id: u32) -> Vec<(u32, String, String, bool)> {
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

pub(crate) use omp::geom::sync::comp_accepts_geom_dim;

pub(super) fn find_import_src_mut(feats: &mut [GeomFeature], feat_id: u32) -> Option<&mut ImportSource> {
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

pub(super) fn import_src_mut(op: &mut GeomOp) -> Option<&mut ImportSource> {
    match op {
        GeomOp::PointsCsv { src }
        | GeomOp::ShellMeshImport { src }
        | GeomOp::SurfaceImport { src }
        | GeomOp::VolumeImport { src } => Some(src),
        _ => None,
    }
}

/// Detects the highest element dimension present in a solver/volume mesh file
/// (`.bdf`, `.nas`, `.dat`, `.inp`, `.msh`, `.node`, `.ele`), if readable.
pub(super) fn detect_mesh_file_dim(path: &std::path::Path, embedded_bytes: Option<&[u8]>) -> Option<GeomDim> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    let elem_dim_to_geom = |d: usize| match d {
        1 => GeomDim::D1,
        2 => GeomDim::D2,
        _ => GeomDim::D3,
    };
    let text_from_bytes = embedded_bytes.and_then(|b| std::str::from_utf8(b).ok());
    let path_str = path.display().to_string();
    match ext.as_str() {
        "bdf" | "nas" | "dat" | "blk" | "bulk" => {
            let parsed = if let Some(t) = text_from_bytes {
                omp::fe::nastran::parse(t).and_then(|d| d.to_model()).ok()
            } else {
                omp::fe::deck::read(&path_str).ok()
            };
            parsed.map(|m| elem_dim_to_geom(m.mesh.shape.dim()))
        }
        "inp" => {
            let parsed = if let Some(t) = text_from_bytes {
                omp::fe::abaqus::parse(t).and_then(|d| d.to_model()).ok()
            } else {
                omp::fe::deck::read(&path_str).ok().or_else(|| {
                    omp::fe::io::read_volume_mesh(&path_str).ok().map(|mesh| omp::fe::deck::DeckModel {
                        mesh,
                        ..Default::default()
                    })
                })
            };
            parsed.map(|m| elem_dim_to_geom(m.mesh.shape.dim()))
        }
        "msh" | "node" | "ele" | "vtk" | "vtu" => {
            omp::fe::io::read_volume_mesh(&path_str)
                .ok()
                .map(|m| elem_dim_to_geom(m.shape.dim()))
        }
        _ => None,
    }
}

pub(super) fn build_imported_asset(
    path: &std::path::Path,
    project: &Project,
    embedded_bytes: Option<&[u8]>,
) -> GeometryAsset {
    build_imported_asset_scaled(path, project, embedded_bytes, 1.0)
}

pub(super) fn build_imported_asset_scaled(
    path: &std::path::Path,
    project: &Project,
    embedded_bytes: Option<&[u8]>,
    scale: f64,
) -> GeometryAsset {
    let path_str = path.display().to_string();
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("Import");
    let mut src = ImportSource::from_path(&path_str);
    src.scale = if scale.is_finite() && scale > 0.0 { scale } else { 1.0 };
    if let Some(bytes) = embedded_bytes {
        src.embed_bytes(bytes);
    }
    let (dim, shape, mesh_spec) = match ext.as_str() {
        "csv" => (GeomDim::D1, GeomOp::PointsCsv { src }, None),
        "dxf" => (GeomDim::D2, GeomOp::ShellMeshImport { src }, Some(default_mesh_spec(GeomDim::D2))),
        "msh" | "inp" | "node" | "ele" | "bdf" | "nas" | "dat" | "blk" | "bulk" => {
            // `GeomOp::VolumeImport` is currently only allowed in `GeomDim::D3` by core evaluation;
            // keep `dim = D3` so evaluation succeeds, while auto-enabling `mesh_spec` and letting
            // callers warn if `detect_mesh_file_dim` found 2D elements.
            let detected = detect_mesh_file_dim(path, embedded_bytes).unwrap_or(GeomDim::D3);
            let mut spec = default_mesh_spec(GeomDim::D3);
            spec.enabled = true;
            if detected == GeomDim::D2 {
                // Keep a valid D3 shape in `mesh_spec` so `eval_3d` and `allowed_shapes(D3)` stay consistent;
                // `read_volume_mesh` preserves the file's actual 2D element shape on mesh load.
                spec.preset = Some(MeshPreset::Medium);
            }
            (GeomDim::D3, GeomOp::VolumeImport { src }, Some(spec))
        }
        _ => (GeomDim::D3, GeomOp::SurfaceImport { src }, None),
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
        mesh_spec,
        next_feature_id: 2,
        ..GeometryAsset::default()
    }
}

pub(super) fn allowed_shapes(dim: GeomDim) -> &'static [(ElemShape, &'static str)] {
    match dim {
        GeomDim::D1 => &[(ElemShape::Seg2, "Seg2 (2-node line)"), (ElemShape::Seg3, "Seg3 (3-node quadratic line)")],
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

pub(crate) fn default_mesh_spec(dim: GeomDim) -> MeshSpec {
    MeshSpec {
        enabled: true,
        shape: allowed_shapes(dim)[0].0,
        preset: Some(MeshPreset::Medium),
        size: 0.05,
        min_size: 0.01,
        growth: 1.35,
        auto_refine: true,
        crease_angle: DEFAULT_CREASE_ANGLE,
        backend: MeshBackendOverride::Default,
        ext: Default::default(),
    }
}

// ============================================================================
// Nastran / Abaqus deck: constraints, loads and material
// ============================================================================

pub(super) fn is_deck_path(path: &str) -> bool {
    let l = path.to_lowercase();
    omp::fe::deck::is_nastran(path) || l.ends_with(".inp")
}

/// Deck file of a volume-import asset (path-based imports only), if it is one.
pub(super) fn deck_path_of(project: &Project, asset_id: u32) -> Option<String> {
    let a = project.geometry(asset_id)?;
    a.features.iter().find_map(|f| match &f.shape {
        GeomOp::VolumeImport { src } if is_deck_path(&src.path) && std::path::Path::new(&src.path).is_file() => {
            Some(src.path.clone())
        }
        _ => None,
    })
}

/// First component of the model bound to the geometry asset (the FE part the deck is applied to).
pub(super) fn bound_part(project: &Project, asset_id: u32) -> Option<u32> {
    project.components.iter().find(|c| c.geom.as_ref().is_some_and(|g| g.asset_id == asset_id)).map(|c| c.id)
}

pub(super) fn apply_deck_file(project: &mut Project, part: u32, path: &str) -> Result<String, String> {
    let model = omp::fe::deck::read(path)?;
    let r = omp::fe::deck::apply_deck(project, part, &model)?;
    let mut msg = format!(
        "Applied deck '{path}': {}, {}{}",
        crate::app::viewkit::plural(r.supports, "support"),
        crate::app::viewkit::plural(r.loads, "load"),
        if r.material { ", material" } else { "" }
    );
    if let Some(w) = r.warnings.first() {
        msg.push_str(&format!(" ({}, first: {w})", crate::app::viewkit::plural(r.warnings.len(), "note")));
    }
    Ok(msg)
}

/// After a deck import with the checkbox on: apply it when an FE part is already bound, otherwise
/// say what to do next.
pub(super) fn note_deck_import(project: &mut Project, st: &mut GeomEditorState, path: &std::path::Path) {
    let ps = path.display().to_string();
    if !st.apply_deck || !is_deck_path(&ps) {
        return;
    }
    let Some(id) = st.selected_asset else { return };
    match bound_part(project, id) {
        Some(part) => match apply_deck_file(project, part, &ps) {
            Ok(msg) => st.set_status(msg),
            Err(e) => st.set_status_as(Severity::Error, format!("Deck not applied: {e}")),
        },
        None => st.set_status(format!(
            "Imported '{ps}'. Bind an FE part to the geometry, then press 'Apply deck to bound part'."
        )),
    }
}

pub(super) fn preview_bounds(prev: &omp::geom::PreviewMesh) -> Option<([f64; 3], [f64; 3])> {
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

pub(super) fn mesh_bounds(mesh: &Mesh) -> Option<([f64; 3], [f64; 3])> {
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
pub(super) fn sync_orbit_center(st: &mut GeomEditorState, bounds: Option<([f64; 3], [f64; 3])>) -> Option<[f64; 3]> {
    let (lo, hi) = bounds?;
    let center = [(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5];
    if st.fit_requested || !st.view3d.fitted {
        st.view3d.fit_box(lo, hi);
        st.fit_requested = false;
    }
    Some(center)
}

/// Zero-allocation deterministic hash of a `GeomSelector` for gizmo cache invalidation.
pub(super) fn hash_geom_selector(s: &GeomSelector, h: &mut impl Hasher) {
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
        GeomSelector::FaceName { name, body, hint_point } => {
            name.hash(h);
            body.hash(h);
            if let Some(p) = hint_point {
                for x in p {
                    x.to_bits().hash(h);
                }
            }
        }
        GeomSelector::All => {}
    }
}

pub(super) fn preview_plane_faces(prev: &omp::geom::PreviewMesh, pt: [f64; 3], n: [f64; 3], tol: f64) -> Vec<u32> {
    let mut all_ok: HashMap<u32, bool> = HashMap::new();
    for (ti, t) in prev.tris.iter().enumerate() {
        let fid = prev.face_ids.get(ti).copied().unwrap_or(0);
        let ok = t.iter().all(|&vi| {
            prev.verts.get(vi as usize).is_some_and(|p| omp::fe::geom::dot(omp::fe::geom::sub(*p, pt), n).abs() <= tol)
        });
        let entry = all_ok.entry(fid).or_insert(true);
        if !ok {
            *entry = false;
        }
    }
    all_ok.into_iter().filter_map(|(fid, ok)| ok.then_some(fid)).collect()
}

/// Weld 3D points within `eps` into canonical integer IDs (using a 27-neighbor spatial grid so
/// points near cell boundaries still weld cleanly).
fn weld_points(pts: &[[f64; 3]], eps: f64) -> (Vec<u32>, Vec<[f64; 3]>) {
    let cell = (eps * 2.0).max(1e-9);
    let inv = 1.0 / cell;
    let eps2 = eps * eps;
    let mut grid: HashMap<(i64, i64, i64), Vec<u32>> = HashMap::with_capacity(pts.len());
    let mut canon = Vec::with_capacity(pts.len());
    let mut reps: Vec<[f64; 3]> = Vec::new();
    for &p in pts {
        let gx = (p[0] * inv).floor() as i64;
        let gy = (p[1] * inv).floor() as i64;
        let gz = (p[2] * inv).floor() as i64;
        let mut found = None;
        'search: for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(gx + dx, gy + dy, gz + dz)) {
                        for &rid in bucket {
                            let q = reps[rid as usize];
                            let d2 = (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2);
                            if d2 <= eps2 {
                                found = Some(rid);
                                break 'search;
                            }
                        }
                    }
                }
            }
        }
        let cid = match found {
            Some(rid) => rid,
            None => {
                let rid = reps.len() as u32;
                reps.push(p);
                grid.entry((gx, gy, gz)).or_default().push(rid);
                rid
            }
        };
        canon.push(cid);
    }
    (canon, reps)
}

fn points_diag(pts: &[[f64; 3]]) -> f64 {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in pts {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    if lo[0].is_finite() { omp::fe::geom::dist(lo, hi).max(1e-6) } else { 1.0 }
}

fn seg_dist_3d(x: [f64; 3], a: [f64; 3], b: [f64; 3]) -> f64 {
    let ab = omp::fe::geom::sub(b, a);
    let len2 = omp::fe::geom::dot(ab, ab);
    let t = if len2 > 1e-30 { (omp::fe::geom::dot(omp::fe::geom::sub(x, a), ab) / len2).clamp(0.0, 1.0) } else { 0.0 };
    omp::fe::geom::dist(x, omp::fe::geom::add(a, omp::fe::geom::scale(ab, t)))
}

pub(super) fn preview_nearest_face(prev: &omp::geom::PreviewMesh, seed: [f64; 3]) -> Option<u32> {
    let mut best_fid = None;
    let mut best_d = f64::INFINITY;
    for (ti, t) in prev.tris.iter().enumerate() {
        let (Some(&a), Some(&b), Some(&c)) =
            (prev.verts.get(t[0] as usize), prev.verts.get(t[1] as usize), prev.verts.get(t[2] as usize))
        else {
            continue;
        };
        let d = omp::fe::geom::dist(seed, omp::fe::geom::closest_on_tri(seed, a, b, c));
        if d < best_d {
            best_d = d;
            best_fid = prev.face_ids.get(ti).copied();
        }
    }
    best_fid
}

pub(super) fn preview_nearest_edge(prev: &omp::geom::PreviewMesh, seed: [f64; 3]) -> Option<u32> {
    let mut best_eid = None;
    let mut best_d = f64::INFINITY;
    for (si, &[ia, ib]) in prev.edge_segs.iter().enumerate() {
        let (Some(&pa), Some(&pb)) = (prev.edge_pts.get(ia as usize), prev.edge_pts.get(ib as usize)) else {
            continue;
        };
        let d = seg_dist_3d(seed, pa, pb);
        if d < best_d {
            best_d = d;
            best_eid = prev.edge_ids.get(si).copied();
        }
    }
    best_eid
}

pub(super) fn preview_tangent_faces(prev: &omp::geom::PreviewMesh, seed: [f64; 3], angle_deg: f64) -> Vec<u32> {
    if prev.tris.is_empty() || prev.verts.is_empty() {
        return Vec::new();
    }
    let cos_lim = angle_deg.clamp(0.0, 180.0).to_radians().cos() - 1e-9;
    let diag = points_diag(&prev.verts);
    let eps = (diag * 1e-5).max(1e-7);

    // Pick seed triangle by exact 3D point-to-triangle distance (not centroid distance).
    let mut start_tri = None;
    let mut best_d = f64::INFINITY;
    for (ti, t) in prev.tris.iter().enumerate() {
        let (Some(&a), Some(&b), Some(&c)) =
            (prev.verts.get(t[0] as usize), prev.verts.get(t[1] as usize), prev.verts.get(t[2] as usize))
        else {
            continue;
        };
        let d = omp::fe::geom::dist(seed, omp::fe::geom::closest_on_tri(seed, a, b, c));
        if d < best_d {
            best_d = d;
            start_tri = Some(ti);
        }
    }
    let Some(s0) = start_tri else {
        return Vec::new();
    };

    // Weld vertices spatially so separate CAD face meshes share canonical edge keys across seams.
    let (canon, reps) = weld_points(&prev.verts, eps);
    let norms: Vec<[f64; 3]> = prev
        .tris
        .iter()
        .map(|t| {
            let a = prev.verts[t[0] as usize];
            let b = prev.verts[t[1] as usize];
            let c = prev.verts[t[2] as usize];
            let n = omp::fe::geom::cross(omp::fe::geom::sub(b, a), omp::fe::geom::sub(c, a));
            let l = omp::fe::geom::norm(n);
            if l < 1e-30 { [0.0; 3] } else { omp::fe::geom::scale(n, 1.0 / l) }
        })
        .collect();

    let mut edge_tris: HashMap<(u32, u32), Vec<usize>> = HashMap::with_capacity(prev.tris.len() * 2);
    for (ti, t) in prev.tris.iter().enumerate() {
        let ct = [canon[t[0] as usize], canon[t[1] as usize], canon[t[2] as usize]];
        for k in 0..3 {
            let (u, v) = (ct[k], ct[(k + 1) % 3]);
            if u != v {
                edge_tris.entry((u.min(v), u.max(v))).or_default().push(ti);
            }
        }
    }

    let mut nbrs: Vec<Vec<usize>> = vec![Vec::new(); prev.tris.len()];
    let mut boundary_edges: Vec<(u32, u32, usize)> = Vec::new();
    for (&(u, v), ts) in &edge_tris {
        if ts.len() == 1 {
            boundary_edges.push((u, v, ts[0]));
        } else {
            for &i in ts {
                for &j in ts {
                    if i != j {
                        nbrs[i].push(j);
                    }
                }
            }
        }
    }

    // Bridge non-conforming T-junction seams where one CAD face has coarser triangle edges along
    // a shared boundary than an adjacent tangent face (e.g. plane meeting a curved fillet).
    if boundary_edges.len() >= 2 && boundary_edges.len() <= 4000 {
        let seam_tol = (eps * 3.0).max(1e-6 * diag);
        let seam_data: Vec<([f64; 3], [f64; 3], [f64; 3], f64, usize)> = boundary_edges
            .iter()
            .map(|&(u, v, ti)| {
                let pa = reps[u as usize];
                let pb = reps[v as usize];
                let mid = omp::fe::geom::scale(omp::fe::geom::add(pa, pb), 0.5);
                let len = omp::fe::geom::dist(pa, pb);
                (pa, pb, mid, len, ti)
            })
            .collect();
        for (idx_a, &(pa, pb, mid_a, len_a, ti)) in seam_data.iter().enumerate() {
            if len_a < 1e-12 {
                continue;
            }
            let dir_a = omp::fe::geom::scale(omp::fe::geom::sub(pb, pa), 1.0 / len_a);
            for &(qa, qb, mid_b, len_b, tj) in &seam_data[idx_a + 1..] {
                if ti == tj || len_b < 1e-12 {
                    continue;
                }
                // Quick bounding check before exact distance
                let max_span = 0.5 * (len_a + len_b) + seam_tol;
                if (mid_a[0] - mid_b[0]).abs() > max_span
                    || (mid_a[1] - mid_b[1]).abs() > max_span
                    || (mid_a[2] - mid_b[2]).abs() > max_span
                {
                    continue;
                }
                let dir_b = omp::fe::geom::scale(omp::fe::geom::sub(qb, qa), 1.0 / len_b);
                if omp::fe::geom::dot(dir_a, dir_b).abs() < 0.995 {
                    continue;
                }
                let touch = seg_dist_3d(mid_a, qa, qb) <= seam_tol || seg_dist_3d(mid_b, pa, pb) <= seam_tol;
                if touch {
                    nbrs[ti].push(tj);
                    nbrs[tj].push(ti);
                }
            }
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
        let ni = norms[ti];
        let degen_i = omp::fe::geom::dot(ni, ni) < 0.5;
        for &nj in &nbrs[ti] {
            if !vis[nj] {
                let n2 = norms[nj];
                let degen_j = omp::fe::geom::dot(n2, n2) < 0.5;
                if degen_i || degen_j || omp::fe::geom::dot(ni, n2) >= cos_lim {
                    vis[nj] = true;
                    q.push_back(nj);
                }
            }
        }
    }
    fids.into_iter().collect()
}

pub(super) fn preview_tangent_edges(prev: &omp::geom::PreviewMesh, seed: [f64; 3], angle_deg: f64) -> Vec<u32> {
    if prev.edge_segs.is_empty() || prev.edge_pts.is_empty() {
        return Vec::new();
    }
    let cos_lim = angle_deg.clamp(0.0, 180.0).to_radians().cos() - 1e-9;
    let diag = points_diag(&prev.edge_pts);
    let eps = (diag * 1e-5).max(1e-7);

    // Pick seed segment by exact 3D point-to-segment distance (not midpoint distance).
    let mut start_seg = None;
    let mut best_d = f64::INFINITY;
    for (si, &[a, b]) in prev.edge_segs.iter().enumerate() {
        let (Some(&pa), Some(&pb)) = (prev.edge_pts.get(a as usize), prev.edge_pts.get(b as usize)) else {
            continue;
        };
        let d = seg_dist_3d(seed, pa, pb);
        if d < best_d {
            best_d = d;
            start_seg = Some(si);
        }
    }
    let Some(s0) = start_seg else {
        return Vec::new();
    };

    // Weld edge endpoints spatially so per-segment `[b, b+1]` polylines and tangent-adjacent CAD
    // edges share canonical endpoint nodes.
    let (canon, reps) = weld_points(&prev.edge_pts, eps);
    let segs: Vec<[u32; 2]> = prev.edge_segs.iter().map(|&[a, b]| [canon[a as usize], canon[b as usize]]).collect();
    let mut vert_segs: HashMap<u32, Vec<usize>> = HashMap::with_capacity(reps.len());
    for (si, &[a, b]) in segs.iter().enumerate() {
        if a != b {
            vert_segs.entry(a).or_default().push(si);
            vert_segs.entry(b).or_default().push(si);
        }
    }

    let unit_dir = |from: u32, to: u32| -> [f64; 3] {
        let d = omp::fe::geom::sub(reps[to as usize], reps[from as usize]);
        let l = omp::fe::geom::norm(d);
        if l < 1e-30 { [0.0; 3] } else { omp::fe::geom::scale(d, 1.0 / l) }
    };

    // Follow the straightest forward continuation at each endpoint (matching `FeSelector::TangentEdge`).
    let mut vis = vec![false; segs.len()];
    let mut q = VecDeque::new();
    vis[s0] = true;
    q.push_back(s0);
    let mut eids = HashSet::new();
    while let Some(si) = q.pop_front() {
        if let Some(&eid) = prev.edge_ids.get(si) {
            eids.insert(eid);
        }
        let [sa, sb] = segs[si];
        if sa == sb {
            continue;
        }
        for (v, o) in [(sa, sb), (sb, sa)] {
            let d_in = unit_dir(o, v);
            let mut best: Option<(usize, f64)> = None;
            if let Some(nbrs) = vert_segs.get(&v) {
                for &sj in nbrs {
                    if sj == si {
                        continue;
                    }
                    let [qa, qb] = segs[sj];
                    let w = if qa == v { qb } else { qa };
                    if w == o {
                        continue;
                    }
                    let cs = omp::fe::geom::dot(d_in, unit_dir(v, w));
                    if best.is_none_or(|b| cs > b.1) {
                        best = Some((sj, cs));
                    }
                }
            }
            if let Some((sj, cs)) = best
                && cs >= cos_lim
                && !vis[sj]
            {
                vis[sj] = true;
                q.push_back(sj);
            }
        }
    }
    eids.into_iter().collect()
}

// ============================================================================
// Helpers: node overrides, caching, 2D shape handle mapping, GeomOp/Selector UI
// ============================================================================

pub(super) fn apply_node_edits(
    asset: &mut GeometryAsset,
    mesh: &Mesh,
    iface_name: &str,
    nodes_hit: &[u32],
    polarity_add: bool,
) {
    let cur =
        asset.node_overrides.iter().find(|o| o.interface_name == iface_name).cloned().unwrap_or_else(|| {
            omp::geom::NodeOverride { interface_name: iface_name.to_string(), ..Default::default() }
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

pub(super) fn patch_resolved_iface(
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

pub(super) fn hash_param_num(p: &ParamNum, h: &mut impl Hasher) {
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

pub(super) fn hash_import_source(src: &ImportSource, h: &mut impl Hasher) {
    src.path.hash(h);
    src.sha256.hash(h);
    src.embedded_b64.as_ref().map(|s| s.len()).hash(h);
    src.scale.to_bits().hash(h);
    for v in src.offset {
        v.to_bits().hash(h);
    }
    src.crease.to_bits().hash(h);
}

pub(super) fn hash_geom_op(op: &GeomOp, h: &mut impl Hasher) {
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
        GeomOp::Gear {
            gear_kind,
            tooth_form,
            teeth,
            mate_teeth,
            module_m,
            pressure_angle_deg,
            helix_angle_deg,
            shaft_angle_deg,
            face_width_m,
            profile_shift,
            ha_star,
            hf_star,
            rho_fp_star,
            backlash_m,
            tip_relief_m,
            tip_relief_len_frac,
            tip_relief_exp,
            root_relief_m,
            profile_crowning_m,
            lead_crowning_m,
            end_relief_m,
            helix_slope_mod_m,
            tip_chamfer_m,
            edge_chamfer_m,
            bore_radius_m,
            rim_thickness_m,
            hub_radius_m,
            hub_length_m,
            web_thickness_m,
            lightening_holes,
            lightening_hole_radius_m,
            center,
            rot_deg,
            phase_deg,
        } => {
            gear_kind.hash(h);
            tooth_form.hash(h);
            teeth.hash(h);
            mate_teeth.hash(h);
            lightening_holes.hash(h);
            for p in [
                module_m,
                pressure_angle_deg,
                helix_angle_deg,
                shaft_angle_deg,
                face_width_m,
                profile_shift,
                ha_star,
                hf_star,
                rho_fp_star,
                backlash_m,
                tip_relief_m,
                tip_relief_len_frac,
                tip_relief_exp,
                root_relief_m,
                profile_crowning_m,
                lead_crowning_m,
                end_relief_m,
                helix_slope_mod_m,
                tip_chamfer_m,
                edge_chamfer_m,
                bore_radius_m,
                rim_thickness_m,
                hub_radius_m,
                hub_length_m,
                web_thickness_m,
                lightening_hole_radius_m,
                phase_deg,
            ] {
                hash_param_num(p, h);
            }
            for p in center.iter().chain(rot_deg) {
                hash_param_num(p, h);
            }
        }
        GeomOp::GearRack {
            n_teeth,
            module_m,
            pressure_angle_deg,
            helix_angle_deg,
            face_width_m,
            backing_height_m,
            ha_star,
            hf_star,
            backlash_m,
            tip_relief_m,
            lead_crowning_m,
            edge_chamfer_m,
            center,
            rot_deg,
        } => {
            n_teeth.hash(h);
            for p in [
                module_m,
                pressure_angle_deg,
                helix_angle_deg,
                face_width_m,
                backing_height_m,
                ha_star,
                hf_star,
                backlash_m,
                tip_relief_m,
                lead_crowning_m,
                edge_chamfer_m,
            ] {
                hash_param_num(p, h);
            }
            for p in center.iter().chain(rot_deg) {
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

pub(super) fn hash_extrude_target(t: &ExtrudeTarget, h: &mut impl Hasher) {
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

pub(super) fn hash_feature(f: &GeomFeature, h: &mut impl Hasher) {
    f.id.hash(h);
    f.name.hash(h);
    f.enabled.hash(h);
    f.op.hash(h);
    f.region.hash(h);
    hash_geom_op(&f.shape, h);
}

pub(super) fn hash_asset_core(asset: &GeometryAsset, h: &mut impl Hasher) {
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

pub(super) fn collect_sub_assets(asset: &GeometryAsset, all_assets: &[GeometryAsset]) -> Vec<GeometryAsset> {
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

pub(super) fn hash_sub_assets(asset: &GeometryAsset, all_assets: &[GeometryAsset], h: &mut impl Hasher) {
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

pub(super) fn hash_env(env: &ParamEnv, h: &mut impl Hasher) {
    env.len().hash(h);
    for (k, (v, u)) in env {
        k.hash(h);
        v.to_bits().hash(h);
        u.hash(h);
    }
}

pub(super) fn eval_cache_key(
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

pub(super) fn resolved_cache_key(asset: &GeometryAsset, mesh_key: &str) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    mesh_key.hash(&mut h);
    serde_json::to_string(&(&asset.interfaces, &asset.node_overrides, &asset.regions)).unwrap_or_default().hash(&mut h);
    h.finish()
}

pub(super) fn mesh_job_key(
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
    spec.backend.hash(&mut h);
    omp::fe::external::settings_fingerprint(spec.backend).hash(&mut h);
    serde_json::to_string(&spec.ext).unwrap_or_default().hash(&mut h);
    hash_env(env, &mut h);
    hash_sub_assets(asset, all_assets, &mut h);
    watch_rev.hash(&mut h);
    let digest_input = format!("{:016x}", h.finish());
    sha256_hex(digest_input.as_bytes())
}

pub(super) fn poll_or_start_eval(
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
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(Duration::from_millis(50));
            }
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

pub(super) fn poll_or_start_mesh(
    ctx: &egui::Context,
    st: &mut GeomEditorState,
    asset: &GeometryAsset,
    all_assets: &[GeometryAsset],
    env: &ParamEnv,
    key: &str,
) -> Option<Result<Arc<Mesh>, String>> {
    let mesh = poll_or_start_mesh_job(ctx, st, asset, all_assets, env, key);
    if st.mesh_asked
        && let Some(result) = &mesh
    {
        st.mesh_asked = false;
        match result {
            Ok(m) => {
                let (nodes, elems) = (m.nodes.len(), m.elems.len());
                st.set_status_as(Severity::Success, format!("Mesh ready: {nodes} nodes, {elems} elements"));
            }
            Err(e) => st.set_status_as(Severity::Error, format!("Meshing failed: {e}")),
        }
    }
    mesh
}

fn poll_or_start_mesh_job(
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
        let m = m.clone();
        st.mesh_want = None;
        st.mesh_now = false;
        st.cancel_mesh_jobs();
        return Some(Ok(m));
    }
    if !st.mesh_now
        && let Some(m) = mesh_asset_ready_with_assets(asset, env, Some(all_assets))
    {
        st.mesh_want = None;
        st.cancel_mesh_jobs();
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
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                ctx.request_repaint_after(Duration::from_millis(50));
            }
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

pub(super) fn is_modifier(op: &GeomOp) -> bool {
    matches!(
        op,
        GeomOp::Transform { .. } | GeomOp::Fillet { .. } | GeomOp::Chamfer { .. } | GeomOp::CompoundPartition { .. }
    )
}

pub(crate) fn geom_op_name(op: &GeomOp) -> &'static str {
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
        GeomOp::Gear { .. } => "Involute Gear",
        GeomOp::GearRack { .. } => "Gear Rack",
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

pub(crate) fn feature_templates(dim: GeomDim) -> Vec<(&'static str, GeomOp, BoolOpOrMod)> {
    match dim {
        GeomDim::D1 => vec![
            ("Line", GeomOp::Line { a: v3_num([0.0; 3]), b: v3_num([1.0, 0.0, 0.0]) }, BoolOpOrMod::Union),
            (
                "Arc",
                GeomOp::Arc {
                    center: v3_num([0.0; 3]),
                    start: v3_num([0.5, 0.0, 0.0]),
                    axis: v3_num([0.0, 0.0, 1.0]),
                    angle_deg: ParamNum::Num(90.0),
                },
                BoolOpOrMod::Union,
            ),
            (
                "Polyline",
                GeomOp::Polyline {
                    pts: vec![v3_num([0.0; 3]), v3_num([0.5, 0.2, 0.0]), v3_num([1.0, 0.0, 0.0])],
                    closed: false,
                },
                BoolOpOrMod::Union,
            ),
            (
                "Helix",
                GeomOp::Helix {
                    center: v3_num([0.0; 3]),
                    axis: v3_num([0.0, 0.0, 1.0]),
                    radius: ParamNum::Num(0.1),
                    pitch: ParamNum::Num(0.05),
                    turns: ParamNum::Num(3.0),
                },
                BoolOpOrMod::Union,
            ),
            (
                "Spline",
                GeomOp::Spline {
                    ctrl: vec![
                        v3_num([0.0; 3]),
                        v3_num([0.4, 0.2, 0.0]),
                        v3_num([0.8, -0.1, 0.0]),
                        v3_num([1.2, 0.0, 0.0]),
                    ],
                    closed: false,
                    samples: 48,
                },
                BoolOpOrMod::Union,
            ),
            ("Points CSV", GeomOp::PointsCsv { src: ImportSource::default() }, BoolOpOrMod::Union),
            (
                "Transform",
                GeomOp::Transform { translate: v3_num([0.0; 3]), rot_deg: v3_num([0.0; 3]), scale: ParamNum::Num(1.0) },
                BoolOpOrMod::Modify,
            ),
        ],
        GeomDim::D2 => vec![
            (
                "Rectangle",
                GeomOp::Rect { center: v2_num([0.0, 0.0]), size: v2_num([0.4, 0.2]), angle_deg: ParamNum::Num(0.0) },
                BoolOpOrMod::Union,
            ),
            ("Circle", GeomOp::Circle { center: v2_num([0.0, 0.0]), radius: ParamNum::Num(0.15) }, BoolOpOrMod::Union),
            (
                "Ellipse",
                GeomOp::Ellipse { center: v2_num([0.0, 0.0]), semi: v2_num([0.2, 0.1]), angle_deg: ParamNum::Num(0.0) },
                BoolOpOrMod::Union,
            ),
            (
                "Polygon",
                GeomOp::Polygon { pts: vec![v2_num([-0.2, -0.1]), v2_num([0.2, -0.1]), v2_num([0.0, 0.2])] },
                BoolOpOrMod::Union,
            ),
            (
                "Regular Polygon",
                GeomOp::RegularPolygon {
                    center: v2_num([0.0, 0.0]),
                    radius: ParamNum::Num(0.15),
                    sides: 6,
                    angle_deg: ParamNum::Num(0.0),
                },
                BoolOpOrMod::Union,
            ),
            (
                "NACA Airfoil",
                GeomOp::AirfoilNaca {
                    code: "0012".into(),
                    chord: ParamNum::Num(0.2),
                    origin: v2_num([0.0, 0.0]),
                    angle_deg: ParamNum::Num(0.0),
                    n_pts: 80,
                },
                BoolOpOrMod::Union,
            ),
            (
                "Sketch (Closed)",
                GeomOp::Sketch {
                    start: v2_num([-0.15, 0.0]),
                    segs: vec![Seg::Arc { mid: [0.0, 0.15], to: [0.15, 0.0] }, Seg::Line { to: [-0.15, 0.0] }],
                    closed: true,
                },
                BoolOpOrMod::Union,
            ),
            (
                "Profile (Open)",
                GeomOp::Sketch { start: v2_num([0.0, 0.05]), segs: vec![Seg::Line { to: [0.3, 0.1] }], closed: false },
                BoolOpOrMod::Union,
            ),
            ("Shell Mesh Import", GeomOp::ShellMeshImport { src: ImportSource::default() }, BoolOpOrMod::Union),
            (
                "Transform",
                GeomOp::Transform { translate: v3_num([0.0; 3]), rot_deg: v3_num([0.0; 3]), scale: ParamNum::Num(1.0) },
                BoolOpOrMod::Modify,
            ),
        ],
        GeomDim::D3 => vec![
            (
                "Box",
                GeomOp::Box { center: v3_num([0.0; 3]), size: v3_num([0.2, 0.1, 0.1]), rot_deg: v3_num([0.0; 3]) },
                BoolOpOrMod::Union,
            ),
            ("Sphere", GeomOp::Sphere { center: v3_num([0.0; 3]), radius: ParamNum::Num(0.1) }, BoolOpOrMod::Union),
            (
                "Cylinder",
                GeomOp::Cylinder {
                    a: v3_num([0.0, 0.0, -0.05]),
                    b: v3_num([0.0, 0.0, 0.05]),
                    radius: ParamNum::Num(0.05),
                },
                BoolOpOrMod::Union,
            ),
            (
                "Cone",
                GeomOp::Cone {
                    a: v3_num([0.0, 0.0, -0.05]),
                    b: v3_num([0.0, 0.0, 0.05]),
                    ra: ParamNum::Num(0.06),
                    rb: ParamNum::Num(0.02),
                },
                BoolOpOrMod::Union,
            ),
            (
                "Torus",
                GeomOp::Torus {
                    center: v3_num([0.0; 3]),
                    axis: v3_num([0.0, 0.0, 1.0]),
                    major: ParamNum::Num(0.1),
                    minor: ParamNum::Num(0.03),
                },
                BoolOpOrMod::Union,
            ),
            (
                "Ellipsoid",
                GeomOp::Ellipsoid { center: v3_num([0.0; 3]), semi: v3_num([0.1, 0.06, 0.04]) },
                BoolOpOrMod::Union,
            ),
            (
                "Involute Gear",
                GeomOp::Gear {
                    gear_kind: "External".into(),
                    tooth_form: "Spur".into(),
                    teeth: 20,
                    mate_teeth: 40,
                    module_m: ParamNum::Num(0.005),
                    pressure_angle_deg: ParamNum::Num(20.0),
                    helix_angle_deg: ParamNum::Num(0.0),
                    shaft_angle_deg: ParamNum::Num(90.0),
                    face_width_m: ParamNum::Num(0.020),
                    profile_shift: ParamNum::Num(0.0),
                    ha_star: ParamNum::Num(1.0),
                    hf_star: ParamNum::Num(1.25),
                    rho_fp_star: ParamNum::Num(0.38),
                    backlash_m: ParamNum::Num(0.0),
                    tip_relief_m: ParamNum::Num(0.0),
                    tip_relief_len_frac: ParamNum::Num(0.25),
                    tip_relief_exp: ParamNum::Num(1.5),
                    root_relief_m: ParamNum::Num(0.0),
                    profile_crowning_m: ParamNum::Num(0.0),
                    lead_crowning_m: ParamNum::Num(0.0),
                    end_relief_m: ParamNum::Num(0.0),
                    helix_slope_mod_m: ParamNum::Num(0.0),
                    tip_chamfer_m: ParamNum::Num(0.0),
                    edge_chamfer_m: ParamNum::Num(0.0),
                    bore_radius_m: ParamNum::Num(0.006),
                    rim_thickness_m: ParamNum::Num(0.006),
                    hub_radius_m: ParamNum::Num(0.0),
                    hub_length_m: ParamNum::Num(0.0),
                    web_thickness_m: ParamNum::Num(0.0),
                    lightening_holes: 0,
                    lightening_hole_radius_m: ParamNum::Num(0.0),
                    center: v3_num([0.0; 3]),
                    rot_deg: v3_num([0.0; 3]),
                    phase_deg: ParamNum::Num(0.0),
                },
                BoolOpOrMod::Union,
            ),
            (
                "Gear Rack",
                GeomOp::GearRack {
                    n_teeth: 12,
                    module_m: ParamNum::Num(0.002),
                    pressure_angle_deg: ParamNum::Num(20.0),
                    helix_angle_deg: ParamNum::Num(0.0),
                    face_width_m: ParamNum::Num(0.015),
                    backing_height_m: ParamNum::Num(0.008),
                    ha_star: ParamNum::Num(1.0),
                    hf_star: ParamNum::Num(1.25),
                    backlash_m: ParamNum::Num(0.0),
                    tip_relief_m: ParamNum::Num(0.0),
                    lead_crowning_m: ParamNum::Num(0.0),
                    edge_chamfer_m: ParamNum::Num(0.0),
                    center: v3_num([0.0; 3]),
                    rot_deg: v3_num([0.0; 3]),
                },
                BoolOpOrMod::Union,
            ),
            (
                "Extrude 2D",
                GeomOp::Extrude2D {
                    profile: Box::new(ExtrudeTarget::Inline {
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
                    }),
                    origin: v3_num([0.0; 3]),
                    rot_deg: v3_num([0.0; 3]),
                    dir: v3_num([0.0, 0.0, 0.2]),
                },
                BoolOpOrMod::Union,
            ),
            (
                "Revolve 2D",
                GeomOp::Revolve2D {
                    profile: Box::new(ExtrudeTarget::Inline {
                        features: vec![GeomFeature {
                            id: 1,
                            name: "rect".into(),
                            enabled: true,
                            op: BoolOpOrMod::Union,
                            region: None,
                            shape: GeomOp::Rect {
                                center: v2_num([0.1, 0.0]),
                                size: v2_num([0.04, 0.08]),
                                angle_deg: ParamNum::Num(0.0),
                            },
                        }],
                    }),
                    origin: v3_num([0.0; 3]),
                    rot_deg: v3_num([0.0; 3]),
                    axis_origin: v3_num([0.0; 3]),
                    axis_dir: v3_num([0.0, 1.0, 0.0]),
                    angle_deg: ParamNum::Num(360.0),
                },
                BoolOpOrMod::Union,
            ),
            ("Surface Import", GeomOp::SurfaceImport { src: ImportSource::default() }, BoolOpOrMod::Union),
            ("Volume Import", GeomOp::VolumeImport { src: ImportSource::default() }, BoolOpOrMod::Union),
            (
                "Transform",
                GeomOp::Transform { translate: v3_num([0.0; 3]), rot_deg: v3_num([0.0; 3]), scale: ParamNum::Num(1.0) },
                BoolOpOrMod::Modify,
            ),
            ("Fillet", GeomOp::Fillet { edge_ids: Vec::new(), radius: ParamNum::Num(0.005) }, BoolOpOrMod::Modify),
            ("Chamfer", GeomOp::Chamfer { edge_ids: Vec::new(), dist: ParamNum::Num(0.005) }, BoolOpOrMod::Modify),
            ("Compound Partition", GeomOp::CompoundPartition { targets: Vec::new() }, BoolOpOrMod::Partition),
        ],
    }
}

pub(super) fn geom_sel_name(s: &GeomSelector) -> &'static str {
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
        GeomSelector::FaceName { .. } => "Face name",
        GeomSelector::All => "All",
    }
}

pub(super) fn quat_rotate(q: [f64; 4], v: [f64; 3]) -> [f64; 3] {
    let [w, qx, qy, qz] = q;
    let tx = 2.0 * (qy * v[2] - qz * v[1]);
    let ty = 2.0 * (qz * v[0] - qx * v[2]);
    let tz = 2.0 * (qx * v[1] - qy * v[0]);
    [v[0] + w * tx + (qy * tz - qz * ty), v[1] + w * ty + (qz * tx - qx * tz), v[2] + w * tz + (qx * ty - qy * tx)]
}

pub(super) fn transform_point(tf: &omp_cad::Transform3D, p: [f64; 3]) -> [f64; 3] {
    let r = quat_rotate(tf.quat, p);
    [r[0] + tf.pos[0], r[1] + tf.pos[1], r[2] + tf.pos[2]]
}

pub(crate) fn eval_assembly_solids(asm: &omp_cad::AssemblyAsset) -> BTreeMap<String, omp_cad::EvaluatedSolid> {
    let mut map = BTreeMap::new();
    for p in &asm.parts {
        if let Ok(s) = omp_cad::evaluate_part_solid(p) {
            map.insert(p.id.clone(), s);
        }
    }
    map
}

pub(super) fn asm_mesh_cache_key(
    ai: usize,
    asm: &omp_cad::AssemblyAsset,
    eval_cache: &BTreeMap<String, omp_cad::EvaluatedSolid>,
    materials: &[omp::materials::MaterialDef],
    dark: bool,
) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    ai.hash(&mut h);
    dark.hash(&mut h);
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

#[cfg(test)]
mod section_tests {
    use super::SectionCut;

    #[test]
    fn section_cut_hides_what_lies_beyond_the_plane() {
        let (lo, hi) = ([0.0, 0.0, 0.0], [2.0, 4.0, 1.0]);
        let mut cut = SectionCut { on: true, axis: 1, pos: 0.25 };
        assert!(cut.keeps([1.9, 1.0, 0.9], lo, hi));
        assert!(!cut.keeps([0.1, 1.1, 0.1], lo, hi));
        cut.on = false;
        assert!(cut.keeps([0.1, 1.1, 0.1], lo, hi));
    }
}
