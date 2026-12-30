//! Embedded SolidCraft CAD workspace helpers for OpenMultiPhysics.
//!
//! Hosts the native `solidcraft_embed::EmbeddedCadEditor` (`SolveApp` in `embed_editor` mode),
//! synchronizes `CadDocument` JSON and tessellated bodies with `Project::cad_documents` and
//! `Project::geometries`, provides software `View3D` preview fallback when `wgpu` is unavailable,
//! handles contextual face quick actions (create interface, assign material, refine mesh),
//! simulation prep (defeature, mid-surface, beam centerline, fluid enclosure), and unified
//! conversion to OpenMultiPhysics models.

use super::doc::Doc;
use super::geom_editor::{
    EditorOut, GeomEditorStage, GeomEditorState, GeomPickMode, GeomStep, GeomViewTarget, default_mesh_spec,
};
use super::geom_nav::{self, Bounds};
use super::viewkit::Severity;
use super::icons::{self, ui as ic};
use super::ribbon::GeomSubView;
use super::theme;
use super::view3d::{CadPreview, DrawOpts, PickEntityKind};
use eframe::egui::{self, Color32, RichText, Stroke};
use eframe::egui_wgpu::RenderState;
use omp::geom::cad_bridge::{self, ConvertOptions};
use omp::geom::eval::case_env;
use omp::geom::solidcraft_bridge::{
    self, convert_cad_document_with_notes, geom_asset_to_cad_document, sync_cad_document_bodies,
    sync_cad_document_sketches,
};
use omp::geom::{
    CadDocument, CadSourceRef, CadSourceTarget, GeomDim, GeomEntityKind, GeomInterfaceDef, GeomSelector,
    GeometryAsset, PreviewMesh,
};
use omp::materials::{self, MaterialState};
use omp::model::Project;
use omp::run::Snapshot;
use serde_json::json;
use solidcraft_embed::{BodyTessSi, JointSummarySi, SketchAreaSi, SolidCraftHost};
use solidcraft_embed_ui::{EmbeddedCadEditor, HostSecondarySwitcher, HostWorkspace};
use std::collections::{BTreeMap, BTreeSet};
use std::hash::{Hash, Hasher};

/// What "Convert to model" does with the components that the model has already.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ConvertMode {
    Replace,
    #[default]
    Append,
}

/// Cached resolved material entry for searchable material pickers.
#[derive(Clone)]
pub struct CachedMaterialRow {
    pub id: String,
    pub name: String,
    pub is_project: bool,
    pub package: Option<String>,
    pub swatch: Color32,
    pub rho: f64,
}

/// Builds (or reuses cached) sorted, resolved material list combining project materials and global library.
pub fn cached_material_rows<'a>(
    project: &Project,
    cache_key: &mut u64,
    cache: &'a mut Vec<CachedMaterialRow>,
) -> &'a [CachedMaterialRow] {
    let library = materials::library_materials();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    project.materials.len().hash(&mut h);
    for m in &project.materials {
        m.id.hash(&mut h);
        m.name.hash(&mut h);
        m.color.hash(&mut h);
    }
    library.entries.len().hash(&mut h);
    let key = h.finish();
    if *cache_key != key || cache.is_empty() {
        let state = MaterialState::default();
        let mut seen = BTreeSet::new();
        let mut rows = Vec::with_capacity(project.materials.len() + library.entries.len());
        for m in &project.materials {
            seen.insert(m.id.clone());
            let app = m.effective_appearance();
            let res = m.resolve(&state, &project.tables);
            rows.push(CachedMaterialRow {
                id: m.id.clone(),
                name: m.name.clone(),
                is_project: true,
                package: None,
                swatch: Color32::from_rgb(app.color[0], app.color[1], app.color[2]),
                rho: res.rho,
            });
        }
        for e in &library.entries {
            if !seen.contains(&e.material.id) {
                let m = &e.material;
                let app = m.effective_appearance();
                let res = m.resolve(&state, &[]);
                rows.push(CachedMaterialRow {
                    id: m.id.clone(),
                    name: m.name.clone(),
                    is_project: false,
                    package: e.package.clone(),
                    swatch: Color32::from_rgb(app.color[0], app.color[1], app.color[2]),
                    rho: res.rho,
                });
            }
        }
        rows.sort_by(|a, b| b.is_project.cmp(&a.is_project).then_with(|| a.name.cmp(&b.name)));
        *cache = rows;
        *cache_key = key;
    }
    cache.as_slice()
}

/// Lean per-document CAD UI state supporting the embedded SolidCraft editor, software fallback
/// preview, Physics setup stage, simulation prep, and conversion modal.
pub struct CadUiState {
    pub mat_cache_key: u64,
    pub mat_cache: Vec<CachedMaterialRow>,
    pub material_filter: String,
    pub confirm_convert: bool,
    pub convert_mode: ConvertMode,
    /// Cached evaluated bodies in SI units for the active `CadDocument`.
    pub cached_bodies: Vec<BodyTessSi>,
    /// Cached assembly joints in SI units for the active `CadDocument`.
    pub cached_joints: Vec<JointSummarySi>,
    /// Cached closed sketches for the active `CadDocument`.
    pub cached_sketches: Vec<SketchAreaSi>,
    /// The live editor holds a blank design that is not part of the project yet (it is added with the first edit).
    pub scratch: bool,
    /// Editor revision that the project holds; a different one still has to be stored.
    pub synced_rev: Option<u64>,
    /// Model edits made in Design since the last CAD edit. Undo takes these back before the steps of the CAD editor.
    pub model_edits: u32,
    /// Model edits of `model_edits` that were undone and can be redone.
    pub model_undone: u32,
    /// Set by `Doc::undo_last` / `Doc::redo_last` when stepping SolidCraft's own undo/redo stack,
    /// so the next sync reconciles `Doc::base` without pushing a forward snapshot onto `Doc::undo`.
    pub cad_undo_redo_sync: bool,
    /// The material of a body was changed; its geometry still has to take it over.
    pub material_changed: bool,
    /// `(doc_id, revision)` for which `cached_bodies` / `cached_joints` were built.
    pub cached_bodies_key: Option<(String, u64)>,
    /// Combined software-preview mesh built from `cached_bodies` (used when `wgpu` is unavailable
    /// or during Physics setup viewport rendering).
    pub cached_sw_preview: Option<PreviewMesh>,
    /// Face-id range `[start, end)` per body inside `cached_sw_preview`.
    pub cached_sw_body_faces: Vec<(u32, u32)>,
    /// Bounding box of `cached_sw_preview`.
    pub cached_sw_bounds: Option<Bounds>,
    /// Body currently focused in Physics setup / simulation prep.
    pub selected_body_name: Option<String>,
    // Simulation prep parameters & status
    pub prep_log: String,
    pub defeature_min_area: f64,
    pub defeature_max_fillet_r: f64,
    pub midsurface_max_t: f64,
    pub enclosure_pad: [f64; 3],
    // Transient status message
    pub status_msg: String,
    pub status_severity: Severity,
    pub status_at: Option<std::time::Instant>,
    /// The message reports a change that it offers to take back.
    pub status_undo: bool,
    /// `(doc_id, revision)` and the text of [`cad_problem_for_project`] at it.
    feature_problem: Option<(Option<String>, u64, Option<String>)>,
}

impl Default for CadUiState {
    fn default() -> Self {
        Self {
            mat_cache_key: 0,
            mat_cache: Vec::new(),
            material_filter: String::new(),
            confirm_convert: false,
            convert_mode: ConvertMode::Append,
            cached_bodies: Vec::new(),
            cached_joints: Vec::new(),
            cached_sketches: Vec::new(),
            scratch: false,
            synced_rev: None,
            model_edits: 0,
            model_undone: 0,
            cad_undo_redo_sync: false,
            material_changed: false,
            cached_bodies_key: None,
            cached_sw_preview: None,
            cached_sw_body_faces: Vec::new(),
            cached_sw_bounds: None,
            selected_body_name: None,
            prep_log: String::new(),
            defeature_min_area: 1e-5,
            defeature_max_fillet_r: 0.005,
            midsurface_max_t: 0.02,
            enclosure_pad: [0.2, 0.2, 0.2],
            status_msg: String::new(),
            status_severity: Severity::Info,
            status_undo: false,
            feature_problem: None,
            status_at: None,
        }
    }
}

impl CadUiState {
    pub fn set_status(&mut self, msg: impl Into<String>, severity: Severity) {
        self.status_at = Some(std::time::Instant::now());
        self.status_msg = msg.into();
        self.status_severity = severity;
        self.status_undo = false;
    }

    /// Takes the message away once what it tells is no longer true.
    pub fn clear_status(&mut self) {
        self.status_at = None;
    }

    pub fn invalidate_cache(&mut self) {
        self.cached_bodies_key = None;
        self.cached_sw_preview = None;
        self.cached_sw_body_faces.clear();
        self.cached_sw_bounds = None;
        self.feature_problem = None;
    }
}

/// What Model check and the status bar say about the features of the open CAD design: how many could not
/// be built, else how many have a warning. None when all are fine.
pub fn cad_problem(st: &mut GeomEditorState) -> Option<String> {
    let ed = st.embedded_cad.as_ref()?;
    let doc_id = st.embedded_doc_id.clone();
    let revision = ed.revision();
    if let Some((cached_doc, r, text)) = &st.cad_ui.feature_problem
        && *cached_doc == doc_id
        && *r == revision
    {
        return text.clone();
    }
    let (mut failed, mut warned) = (0, 0);
    for f in ed.features().iter().filter(|f| !f.suppressed && !f.rolled_back) {
        failed += usize::from(f.has_error);
        warned += usize::from(!f.has_error && f.warning.is_some());
    }
    let text = if failed > 0 {
        Some(format!("CAD: {} could not be built", super::viewkit::plural(failed, "feature")))
    } else if warned > 0 {
        Some(format!("CAD: {}", super::viewkit::plural(warned, "feature warning")))
    } else {
        None
    };
    st.cad_ui.feature_problem = Some((doc_id, revision, text.clone()));
    text
}

/// Active-document-scoped variant of [`cad_problem`]. Returns `None` (and clears any stale cached
/// warning) when the embedded CAD editor does not belong to a CAD document on `project` (and is not
/// an active scratch CAD design).
pub fn cad_problem_for_project(st: &mut GeomEditorState, project: &Project) -> Option<String> {
    let scoped = if st.cad_ui.scratch {
        true
    } else if let Some(id) = st.embedded_doc_id.as_deref() {
        project.cad_document(id).is_some()
    } else {
        false
    };
    if !scoped {
        st.cad_ui.feature_problem = None;
        return None;
    }
    cad_problem(st)
}

/// Builds a combined [`PreviewMesh`] (with persistent `face_names`) and per-body face ranges from
/// `BodyTessSi` entries.
pub fn build_preview_from_bodies(bodies: &[BodyTessSi]) -> (PreviewMesh, Vec<(u32, u32)>, Option<Bounds>) {
    let mut mesh = PreviewMesh::default();
    let mut ranges = Vec::with_capacity(bodies.len());
    let mut face_offset = 0u32;
    let mut edge_offset = 0u32;
    for body in bodies {
        let vbase = mesh.verts.len() as u32;
        mesh.verts.extend_from_slice(&body.verts_m);
        for t in &body.tris {
            mesh.tris.push([t[0] + vbase, t[1] + vbase, t[2] + vbase]);
        }
        let mut max_f = 0u32;
        if body.tri_face.len() == body.tris.len() {
            for &f in &body.tri_face {
                max_f = max_f.max(f + 1);
                mesh.face_ids.push(f + face_offset);
            }
        } else {
            max_f = 1;
            mesh.face_ids.extend(std::iter::repeat_n(face_offset, body.tris.len()));
        }
        let span = max_f.max(1);
        for local_f in 0..span as usize {
            let fname = body
                .face_names
                .get(local_f)
                .filter(|s| !s.is_empty())
                .cloned()
                .unwrap_or_else(|| unnamed_face(local_f));
            mesh.face_names.push(fname);
        }
        ranges.push((face_offset, face_offset + span));
        face_offset += span;
        for (eid, poly) in body.edges_m.iter().enumerate() {
            for pair in poly.windows(2) {
                let b = mesh.edge_pts.len() as u32;
                mesh.edge_pts.push(pair[0]);
                mesh.edge_pts.push(pair[1]);
                mesh.edge_segs.push([b, b + 1]);
                mesh.edge_ids.push(edge_offset + eid as u32);
            }
        }
        edge_offset += body.edges_m.len().max(1) as u32;
    }
    let bounds = geom_nav::verts_bounds(&mesh.verts);
    (mesh, ranges, bounds)
}

/// The app's palette as a theme file for the embedded CAD editor, so that both look like one program.
fn cad_theme(dark: bool) -> String {
    let hex = |c: Color32| format!("#{:02x}{:02x}{:02x}", c.r(), c.g(), c.b());
    let (accent, panel, alt) = (theme::accent(dark), theme::panel_fill(dark), theme::panel_alt_fill(dark));
    let (line, strong) = (theme::border_subtle(dark), theme::border_default(dark));
    let (ink, dim) = (theme::ink_primary(dark), theme::ink_secondary(dark));
    let groups: &[(Color32, &[&str])] = &[
        (theme::bar_fill(dark), &["app_bar"]),
        (theme::bar_ink(dark), &["app_bar_text"]),
        (alt, &["toolbar", "panel_header", "timeline", "dialog_footer", "subheading_bg", "navigator_face"]),
        (panel, &["panel", "overlay", "dialog_bg", "dialog_body", "heading_bg", "timeline_item"]),
        (line, &["border", "dialog_rule", "navigator_border"]),
        (strong, &["dialog_border", "control_border"]),
        (theme::field_fill(dark), &["field", "control_fill"]),
        (theme::hover_fill(dark), &["hover", "navigator_hover"]),
        (theme::sel_bg(dark), &["selected_bg", "accent_soft"]),
        (ink, &["text", "dialog_label", "form_ink", "selected_ink", "navigator_text", "icon"]),
        (dim, &["text_dim", "form_dim", "timeline_marker"]),
        (accent, &["accent", "form_primary", "chip", "manipulator"]),
        (theme::on_solid(accent), &["on_accent"]),
        (theme::error(dark), &["error", "form_error"]),
        (theme::warn(dark), &["warning"]),
        (theme::canvas_fill(dark), &["viewport_top", "viewport_bottom"]),
    ];
    let colors: BTreeMap<&str, String> =
        groups.iter().flat_map(|(c, keys)| keys.iter().map(|k| (*k, hex(*c)))).collect();
    serde_json::json!({
        "format": "solidcraft-theme/1",
        "name": "Host",
        "base": if dark { "dark" } else { "light" },
        "colors": colors,
    })
    .to_string()
}

/// Name for a face that CAD gave none, by its number on the body.
fn unnamed_face(index: usize) -> String {
    format!("face:{index}")
}

fn hash_str(s: &str) -> u64 {
    super::viewkit::hash_value(s)
}

fn unique_cad_doc_name(project: &Project, base: &str) -> String {
    let taken: BTreeSet<&str> = project.cad_documents.iter().map(|d| d.name.as_str()).collect();
    if !taken.contains(base) {
        return base.to_string();
    }
    (2..)
        .map(|i| format!("{base} {i}"))
        .find(|n| !taken.contains(n.as_str()))
        .unwrap_or_else(|| base.to_string())
}

/// Resolves the active `CadDocument` ID for `st`, without creating a new document.
pub fn resolve_active_cad_doc_id(st: &GeomEditorState, project: &Project) -> Option<String> {
    if let Some(ref id) = st.embedded_doc_id
        && project.cad_document(id).is_some()
    {
        return Some(id.clone());
    }
    if let Some(aid) = st.selected_asset
        && let Some(asset) = project.geometry(aid)
        && let Some(ref src) = asset.cad_source
        && project.cad_document(&src.doc_id).is_some()
    {
        return Some(src.doc_id.clone());
    }
    project.cad_documents.first().map(|d| d.id.clone())
}

/// Creates a brand new empty `CadDocument`, stores it on `project`, and loads it into `st.embedded_cad`.
pub fn create_new_cad_document(
    st: &mut GeomEditorState,
    project: &mut Project,
    render_state: Option<&RenderState>,
) -> String {
    persist_embedded_to_project(st, project);
    load_editor(st, None, render_state);
    let doc_id = add_editor_document(st, project);
    st.last_selection = Default::default();
    doc_id
}

/// Adds the design in the live editor to `project` as a new document and makes it the active one.
fn add_editor_document(st: &mut GeomEditorState, project: &mut Project) -> String {
    let name = unique_cad_doc_name(project, "CAD Part");
    let design_json = st.embedded_cad.as_ref().and_then(|ed| ed.to_design_json().ok()).unwrap_or_default();
    let doc_id = project.add_cad_document(CadDocument {
        name,
        design_json,
        default_material_id: Some("steel_s355".to_string()),
        ..Default::default()
    });
    st.embedded_doc_id = Some(doc_id.clone());
    st.view_target = GeomViewTarget::Asset;
    st.cad_ui.scratch = false;
    st.cad_ui.synced_rev = None;
    st.cad_ui.invalidate_cache();
    doc_id
}

/// Puts `json` (`None` or blank: an empty design) into the live editor, which is created on first use.
fn load_editor(st: &mut GeomEditorState, json: Option<&str>, render_state: Option<&RenderState>) {
    let json = json.filter(|j| !j.trim().is_empty());
    let ed = st.embedded_cad.get_or_insert_with(|| {
        let mut ed = EmbeddedCadEditor::new(render_state);
        ed.set_host_workspaces(vec![
            HostWorkspace {
                id: "physics_setup".to_string(),
                label: "Physics setup".to_string(),
                icon: "gear".to_string(),
                description: "Materials, physics roles, CAD joints, simulation prep and model conversion".to_string(),
                tabs: "Assign · Mates · Prepare · Model · Exchange".to_string(),
            },
            HostWorkspace {
                id: "interfaces_regions".to_string(),
                label: "Interfaces and regions".to_string(),
                icon: "boundary".to_string(),
                description: "Named boundary interfaces, geometry regions, and face/edge/point selection".to_string(),
                tabs: "Interfaces · Regions · View · Exchange".to_string(),
            },
            HostWorkspace {
                id: "mesh".to_string(),
                label: "Mesh".to_string(),
                icon: "mesh_body".to_string(),
                description: "Finite-element mesh generation, sizing, refinement, and quality diagnostics".to_string(),
                tabs: "Mesh · Check · Exchange".to_string(),
            },
        ]);
        ed
    });
    ed.ensure_wgpu(render_state);
    if let Some(j) = json {
        if let Err(e) = ed.load_design_json(j) {
            st.cad_ui.set_status(format!("The CAD document cannot be read: {e}"), Severity::Error);
            ed.load_empty();
        }
    } else {
        ed.load_empty();
    }
    st.cad_ui.scratch = false;
    st.cad_ui.synced_rev = Some(ed.revision());
    (st.cad_ui.model_edits, st.cad_ui.model_undone) = (0, 0);
    st.cad_ui.invalidate_cache();
}

/// Brings the live editor back in step after the project was replaced from outside it: by undo or redo, by the
/// assistant, or by opening another model. Without this the editor would write its old design back.
pub fn follow_project(st: &mut GeomEditorState, project: &Project) {
    st.cad_ui.cached_bodies_key = None;
    let Some(id) = st.embedded_doc_id.clone() else { return };
    let Some(doc) = project.cad_document(&id) else {
        st.embedded_doc_id = None;
        st.embedded_cad = None;
        st.last_selection = Default::default();
        st.cad_ui.synced_rev = None;
        st.cad_ui.invalidate_cache();
        return;
    };
    if let Some(ed) = st.embedded_cad.as_ref()
        && ed.to_design_json().ok().as_deref() != Some(doc.design_json.as_str())
    {
        let edits = (st.cad_ui.model_edits, st.cad_ui.model_undone);
        load_editor(st, Some(&doc.design_json), None);
        (st.cad_ui.model_edits, st.cad_ui.model_undone) = edits;
        st.last_selection = Default::default();
    }
}

/// Whether the selected geometry is a body or a sketch of the design `doc_id`.
fn selection_follows(st: &GeomEditorState, project: &Project, doc_id: &str) -> bool {
    st.selected_asset
        .and_then(|id| project.geometry(id))
        .and_then(|g| g.cad_source.as_ref())
        .is_some_and(|s| s.doc_id == doc_id)
}

/// Switches the active embedded editor to `doc_id` (persisting the previously loaded document first).
pub fn switch_cad_document(
    st: &mut GeomEditorState,
    project: &mut Project,
    doc_id: &str,
    render_state: Option<&RenderState>,
) -> bool {
    if project.cad_document(doc_id).is_none() {
        return false;
    }
    let mut changed = false;
    if st.embedded_doc_id.as_deref() != Some(doc_id) {
        changed |= persist_embedded_to_project(st, project);
    }
    if st.embedded_cad.is_none() || st.embedded_doc_id.as_deref() != Some(doc_id) {
        let json = project.cad_document(doc_id).map(|d| d.design_json.clone());
        load_editor(st, json.as_deref(), render_state);
    }
    st.embedded_doc_id = Some(doc_id.to_string());
    st.last_selection = Default::default();
    st.cad_ui.invalidate_cache();
    // Keep a geometry of this design that is already selected, else take the first one.
    if !selection_follows(st, project, doc_id)
        && let Some(linked) =
            project.geometries.iter().find(|g| g.cad_source.as_ref().is_some_and(|s| s.doc_id == doc_id))
    {
        let prev_asset = st.selected_asset;
        st.selected_asset = Some(linked.id);
        if prev_asset != Some(linked.id) {
            st.reset_for_asset_switch();
        }
    }
    changed
}

/// Lazily initializes `st.embedded_cad` for the active `CadDocument`. Returns its ID.
pub fn ensure_embedded_editor(
    st: &mut GeomEditorState,
    project: &Project,
    render_state: Option<&RenderState>,
) -> Option<String> {
    let target_id = resolve_active_cad_doc_id(st, project)?;

    let need_load = st.embedded_cad.is_none() || st.embedded_doc_id.as_deref() != Some(target_id.as_str());
    if need_load {
        let json = project.cad_document(&target_id).map(|d| d.design_json.clone());
        load_editor(st, json.as_deref(), render_state);
        st.embedded_doc_id = Some(target_id.clone());
    } else if let Some(ed) = st.embedded_cad.as_mut() {
        ed.ensure_wgpu(render_state);
    }
    Some(target_id)
}

/// Serializes the active `EmbeddedCadEditor` back into `project.cad_documents` and synchronizes its
/// bodies into `project.geometries` via `sync_cad_document_bodies`.
pub fn sync_embedded_to_project(st: &mut GeomEditorState, project: &mut Project) -> bool {
    let Some(doc_id) = st.embedded_doc_id.clone() else {
        return false;
    };
    if project.cad_document(&doc_id).is_none() {
        return false;
    }
    let Some(ed) = st.embedded_cad.as_mut() else {
        return false;
    };
    let Ok(json) = ed.to_design_json() else {
        return false;
    };
    if let Some(doc) = project.cad_document_mut(&doc_id) {
        doc.design_json = json;
    }
    let bodies = ed.bodies_si();
    let joints = ed.joints_si();
    let sketches = ed.sketch_areas_si();
    let rev = ed.revision();
    st.cad_ui.synced_rev = Some(rev);
    sync_cad_document_sketches(project, &doc_id, &sketches);
    let asset_ids = sync_cad_document_bodies(project, &doc_id, &bodies);
    if !ed.has_wgpu() {
        let (preview, ranges, bounds) = build_preview_from_bodies(&bodies);
        st.cad_ui.cached_sw_preview = Some(preview);
        st.cad_ui.cached_sw_body_faces = ranges;
        st.cad_ui.cached_sw_bounds = bounds;
    } else {
        st.cad_ui.cached_sw_preview = None;
    }
    st.cad_ui.cached_bodies = bodies;
    st.cad_ui.cached_joints = joints;
    st.cad_ui.cached_sketches = sketches;
    if let Some(&first_id) = asset_ids.first()
        && !selection_follows(st, project, &doc_id)
    {
        st.selected_asset = Some(first_id);
    }
    st.cad_ui.cached_bodies_key = Some((doc_id, rev));
    true
}

/// Persists any unsaved changes from `st.embedded_cad` into `project.cad_documents` (only writes
/// when `design_json` actually differs).
pub fn persist_embedded_to_project(st: &mut GeomEditorState, project: &mut Project) -> bool {
    let Some(doc_id) = st.embedded_doc_id.clone() else {
        return false;
    };
    let (Some(ed), Some(doc)) = (st.embedded_cad.as_ref(), project.cad_document(&doc_id)) else {
        return false;
    };
    if st.cad_ui.synced_rev == Some(ed.revision()) {
        return false;
    }
    if ed.to_design_json().ok().as_deref() == Some(doc.design_json.as_str()) {
        st.cad_ui.synced_rev = Some(ed.revision());
        return false;
    }
    sync_embedded_to_project(st, project)
}

/// Convenience wrapper called by `Doc::save` and before closing/leaving Geometry.
pub fn persist_cad_doc(d: &mut Doc) -> bool {
    let Doc { project, geom_editor, .. } = d;
    persist_embedded_to_project(geom_editor, project)
}

/// Persists any pending CAD document changes, releases GPU viewport textures, and clears scratch
/// mode when leaving `Workspace::Geometry`. Returns `true` if `project` was updated.
pub fn leave_geometry(d: &mut Doc, render_state: Option<&RenderState>) -> bool {
    let changed = persist_cad_doc(d);
    super::geom_editor::retain_cad_views(d, render_state);
    d.geom_editor.cad_ui.scratch = false;
    changed
}

/// Refreshes `st.cad_ui.cached_bodies`, `cached_joints`, and (when `need_sw_mesh` is true)
/// `cached_sw_preview` for the active `CadDocument` without forcing wgpu editor creation.
pub fn refresh_cached_bodies(st: &mut GeomEditorState, project: &Project, need_sw_mesh: bool) {
    let Some(doc_id) = resolve_active_cad_doc_id(st, project) else {
        st.cad_ui.cached_bodies.clear();
        st.cad_ui.cached_joints.clear();
        st.cad_ui.cached_sketches.clear();
        st.cad_ui.cached_bodies_key = None;
        st.cad_ui.cached_sw_preview = None;
        st.cad_ui.cached_sw_bounds = None;
        return;
    };
    // Prefer live EmbeddedCadEditor when it already holds this doc_id.
    if st.embedded_doc_id.as_deref() == Some(doc_id.as_str())
        && let Some(ed) = st.embedded_cad.as_mut()
    {
        let rev = ed.revision();
        let key = (doc_id.clone(), rev);
        if st.cad_ui.cached_bodies_key.as_ref() != Some(&key) {
            st.cad_ui.cached_bodies = ed.bodies_si();
            st.cad_ui.cached_joints = ed.joints_si();
            st.cad_ui.cached_sketches = ed.sketch_areas_si();
            st.cad_ui.cached_bodies_key = Some(key);
            st.cad_ui.cached_sw_preview = None;
        }
    } else if let Some(doc) = project.cad_document(&doc_id) {
        let rev = hash_str(&doc.design_json);
        let key = (doc_id.clone(), rev);
        if st.cad_ui.cached_bodies_key.as_ref() != Some(&key) {
            if !doc.design_json.trim().is_empty()
                && let Ok(mut host) = SolidCraftHost::from_design_json(&doc.design_json)
            {
                st.cad_ui.cached_bodies = host.bodies_si();
                st.cad_ui.cached_joints = host.joints_si();
                st.cad_ui.cached_sketches = host.sketch_areas_si();
            } else {
                st.cad_ui.cached_bodies.clear();
                st.cad_ui.cached_joints.clear();
                st.cad_ui.cached_sketches.clear();
            }
            st.cad_ui.cached_bodies_key = Some(key);
            st.cad_ui.cached_sw_preview = None;
        }
    }
    if need_sw_mesh && st.cad_ui.cached_sw_preview.is_none() && !st.cad_ui.cached_bodies.is_empty() {
        let (preview, ranges, bounds) = build_preview_from_bodies(&st.cad_ui.cached_bodies);
        st.cad_ui.cached_sw_preview = Some(preview);
        st.cad_ui.cached_sw_body_faces = ranges;
        st.cad_ui.cached_sw_bounds = bounds;
    }
    if st.cad_ui.selected_body_name.is_none()
        || !st
            .cad_ui
            .cached_bodies
            .iter()
            .any(|b| Some(b.name.as_str()) == st.cad_ui.selected_body_name.as_deref())
    {
        st.cad_ui.selected_body_name = st.cad_ui.cached_bodies.first().map(|b| b.name.clone());
    }
}

/// Makes geometry `asset_id` editable in CAD: converts its features into a `CadDocument`, links the geometry to it and
/// opens it. The geometry stays the same one for the rest of the model, so components, interfaces, regions and mesh
/// settings keep working. When the conversion is not possible, the project is left as it was.
pub fn convert_legacy_asset_to_cad(
    st: &mut GeomEditorState,
    project: &mut Project,
    asset_id: u32,
    render_state: Option<&RenderState>,
) -> Result<String, String> {
    let asset = project.geometry(asset_id).cloned().ok_or_else(|| format!("Geometry #{asset_id} not found"))?;
    if asset.dim == GeomDim::D1 {
        return Err("a curve has no outline or solid to edit in CAD; change its features instead".into());
    }
    let active_case = project.cases.cases.iter().position(|c| c.active).unwrap_or(0);
    let env = case_env(&project.cases, active_case);
    let mut cad_doc = geom_asset_to_cad_document(&asset, &env)?;
    cad_doc.name = unique_cad_doc_name(project, &cad_doc.name);
    cad_doc.default_material_id = asset
        .regions
        .iter()
        .map(|r| r.name.clone())
        .chain(project.components.iter().filter_map(|c| {
            c.geom.as_ref().filter(|g| g.asset_id == asset_id).and(c.material.clone())
        }))
        .find(|m| materials::find_material(&project.materials, m).is_some());
    let mut host = SolidCraftHost::from_design_json(&cad_doc.design_json)?;
    let (bodies, sketches) = (host.bodies_si(), host.sketch_areas_si());
    let lost_params = solidcraft_bridge::params_lost_in_cad(&asset, &cad_doc, &env);

    let mut next = project.clone();
    let doc_id = next.add_cad_document(cad_doc);
    let lost = solidcraft_bridge::link_converted_asset(&mut next, asset_id, &doc_id, &bodies, &sketches, &env)?;
    *project = next;
    switch_cad_document(st, project, &doc_id, render_state);
    sync_embedded_to_project(st, project);
    st.selected_asset = Some(asset_id);
    st.view_target = GeomViewTarget::Asset;
    st.stage = GeomEditorStage::SketchCad;
    let mut msg = format!("'{}' can now be edited in CAD", asset.name);
    if !lost_params.is_empty() {
        msg += &format!(". Case parameters that no longer change its shape: {}", lost_params.join(", "));
    }
    if !lost.is_empty() {
        msg += &format!(". Interfaces to pick again: {}", lost.join(", "));
    }
    let lost_any = !lost_params.is_empty() || !lost.is_empty();
    st.cad_ui.set_status(msg, if lost_any { Severity::Warn } else { Severity::Success });
    Ok(doc_id)
}

/// Adds a 2D geometry that shows the closed sketch `feature_id` of the active CAD document and follows its edits.
pub fn use_sketch_as_geometry(st: &mut GeomEditorState, project: &mut Project, feature_id: u64) -> Option<u32> {
    let doc_id = resolve_active_cad_doc_id(st, project)?;
    let area = st.cad_ui.cached_sketches.iter().find(|a| a.feature_id == feature_id)?.clone();
    let asset = GeometryAsset {
        name: project.unique_geometry_name(&area.name),
        dim: GeomDim::D2,
        mesh_spec: Some(default_mesh_spec(GeomDim::D2)),
        cad_source: Some(CadSourceRef {
            doc_id: doc_id.clone(),
            target: CadSourceTarget::SketchProfile { sketch_feature_id: feature_id, profile_index: 0 },
        }),
        ..Default::default()
    };
    let id = project.add_geometry(asset);
    sync_cad_document_sketches(project, &doc_id, std::slice::from_ref(&area));
    st.cad_ui.set_status(format!("Sketch '{}' is now a 2D geometry", area.name), Severity::Success);
    Some(id)
}

/// File types with triangles only.
const MESH_FILES: &[&str] = &["3mf", "stl", "obj", "ply", "glb", "gltf"];

/// Imports a specific CAD or mesh file into the active (or newly created) SolidCraft `CadDocument`.
/// `units` is passed for unitless mesh formats (`stl`, `obj`, `ply`).
pub fn import_path_into_cad(
    st: &mut GeomEditorState,
    project: &mut Project,
    path: &std::path::Path,
    render_state: Option<&RenderState>,
    units: Option<&str>,
) -> Result<bool, String> {
    let doc_id = if let Some(id) = ensure_embedded_editor(st, project, render_state) {
        id
    } else {
        create_new_cad_document(st, project, render_state)
    };
    let pstr = path.to_string_lossy().to_string();
    let Some(ed) = st.embedded_cad.as_mut() else {
        return Err("Embedded CAD editor could not be initialized".into());
    };
    let ext = path.extension().unwrap_or_default().to_string_lossy().to_lowercase();
    let is_mesh = MESH_FILES.contains(&ext.as_str());
    let command = if is_mesh { "file.insert_mesh" } else { "file.insert_step" };
    let mut params = json!({ "path": pstr });
    if is_mesh
        && let Some(u) = units
        && let Some(obj) = params.as_object_mut()
    {
        obj.insert("units".to_string(), json!(u));
    }
    let before = ed.bodies_si().len();
    let added = ed.execute(command, params)?;
    let n = ed.bodies_si().len().saturating_sub(before);
    st.embedded_doc_id = Some(doc_id);
    sync_embedded_to_project(st, project);
    st.view_target = GeomViewTarget::Asset;
    let file = path.file_name().unwrap_or_default().to_string_lossy();
    let mut text = format!("Added '{file}' to this design: {}", count(n, "body"));
    if n > 1 && command == "file.insert_step" {
        let name = added.get("component_name").and_then(|v| v.as_str()).unwrap_or("the component");
        text.push_str(&format!(
            ". Its parts are held together. To add joints between them, right-click '{name}' in Design and choose Unlock Contents."
        ));
    }
    st.cad_ui.set_status(text, Severity::Success);
    Ok(true)
}

/// Imports a DXF drawing into the active (or newly created) SolidCraft `CadDocument` as a sketch
/// using `scale_to_mm` to convert file coordinates to millimetres.
pub fn import_dxf_into_cad(
    st: &mut GeomEditorState,
    project: &mut Project,
    path: &std::path::Path,
    render_state: Option<&RenderState>,
    scale_to_mm: f64,
) -> Result<bool, String> {
    let doc_id = if let Some(id) = ensure_embedded_editor(st, project, render_state) {
        id
    } else {
        create_new_cad_document(st, project, render_state)
    };
    let pstr = path.to_string_lossy().to_string();
    let Some(ed) = st.embedded_cad.as_mut() else {
        return Err("Embedded CAD editor could not be initialized".into());
    };
    let scale = if scale_to_mm.is_finite() && scale_to_mm > 0.0 { scale_to_mm } else { 1.0 };
    ed.execute("sketch.insert_dxf", json!({ "path": pstr, "scale": scale }))?;
    st.embedded_doc_id = Some(doc_id);
    sync_embedded_to_project(st, project);
    st.view_target = GeomViewTarget::Asset;
    let file = path.file_name().unwrap_or_default().to_string_lossy();
    st.cad_ui.set_status(format!("Imported DXF '{file}' as a CAD sketch (scale ×{scale} to mm)"), Severity::Success);
    Ok(true)
}

/// Says which bodies of the active design overlap.
pub fn interference_summary(st: &mut GeomEditorState, project: &Project) -> Result<String, String> {
    let doc_id = resolve_active_cad_doc_id(st, project).ok_or("there is no CAD document")?;
    let doc = project.cad_document(&doc_id).ok_or("there is no CAD document")?;
    let found = SolidCraftHost::from_design_json(&doc.design_json)?.execute("inspect.interference", json!({}))?;
    let pairs = found.get("interferences").and_then(|v| v.as_array()).cloned().unwrap_or_default();
    if pairs.is_empty() {
        return Ok("No bodies overlap".into());
    }
    let mut lines: Vec<String> = Vec::new();
    for p in pairs.iter().take(3) {
        let name = |k: &str| p.get(k).and_then(|v| v.as_str()).unwrap_or("?").to_string();
        let volume = p.get("volume_mm3").and_then(|v| v.as_f64()).unwrap_or(0.0);
        lines.push(format!("'{}' and '{}' ({} mm³)", name("a"), name("b"), omp::model::fmt_num(volume)));
    }
    let more = if pairs.len() > 3 { format!(" and {} more", pairs.len() - 3) } else { String::new() };
    Ok(format!("{} overlap: {}{more}", count(pairs.len(), "pair"), lines.join(", ")))
}

/// Computes an approximate centroid hint point `[x, y, z]` in metres for `face_name` on `body_name`
/// from `cached_bodies` (used when recording `GeomSelector::FaceName` for recovery diagnostics).
pub fn face_hint_point(bodies: &[BodyTessSi], body_name: &str, face_name: &str) -> Option<[f64; 3]> {
    let body = bodies.iter().find(|b| b.name == body_name)?;
    let face_idx = body.face_names.iter().position(|n| n == face_name)? as u32;
    let mut sum = [0.0f64; 3];
    let mut count = 0usize;
    for (ti, tri) in body.tris.iter().enumerate() {
        if body.tri_face.get(ti).copied() == Some(face_idx) {
            for &vi in tri {
                if let Some(&p) = body.verts_m.get(vi as usize) {
                    sum[0] += p[0];
                    sum[1] += p[1];
                    sum[2] += p[2];
                    count += 1;
                }
            }
        }
    }
    if count > 0 {
        let inv = 1.0 / count as f64;
        Some([sum[0] * inv, sum[1] * inv, sum[2] * inv])
    } else {
        Some(body.centroid_m)
    }
}

/// Ensures a synced `GeometryAsset` exists for `(doc_id, body_name)` and returns its asset ID.
fn ensure_body_asset(st: &mut GeomEditorState, project: &mut Project, body_name: &str) -> Option<u32> {
    let doc_id = resolve_active_cad_doc_id(st, project)?;
    if let Some(a) = project.geometries.iter().find(|g| {
        g.cad_source.as_ref().is_some_and(|s| {
            s.doc_id == doc_id
                && matches!(&s.target, CadSourceTarget::Body { name, .. } if name == body_name)
                // else it still has the shape from which the design was made, without the faces of the design
                && !g.persistent_face_names.is_empty()
        })
    }) {
        return Some(a.id);
    }
    // Sync bodies from the embedded editor or cached bodies to materialize the GeometryAsset.
    if st.embedded_doc_id.as_deref() == Some(doc_id.as_str()) && st.embedded_cad.is_some() {
        sync_embedded_to_project(st, project);
    } else {
        refresh_cached_bodies(st, project, false);
        if !st.cad_ui.cached_bodies.is_empty() {
            sync_cad_document_bodies(project, &doc_id, &st.cad_ui.cached_bodies);
        }
    }
    project
        .geometries
        .iter()
        .find(|g| {
            g.cad_source.as_ref().is_some_and(|s| {
                s.doc_id == doc_id
                    && matches!(&s.target, CadSourceTarget::Body { name, .. } if name == body_name)
            })
        })
        .map(|g| g.id)
}

/// Creates a persistent `GeomSelector::FaceName` interface for `(body_name, face_name)`.
pub fn create_interface_for_face(
    st: &mut GeomEditorState,
    project: &mut Project,
    body_name: &str,
    face_name: &str,
) -> Option<String> {
    refresh_cached_bodies(st, project, false);
    let hint_point = face_hint_point(&st.cad_ui.cached_bodies, body_name, face_name);
    let aid = ensure_body_asset(st, project, body_name)?;
    let asset = project.geometry_mut(aid)?;
    let on_face = |i: &GeomInterfaceDef| match i.selectors.as_slice() {
        [GeomSelector::FaceName { name, .. }] => name == face_name,
        _ => false,
    };
    if let Some(existing) = asset.interfaces.iter().find(|i| on_face(i)).map(|i| i.name.clone()) {
        st.selected_asset = Some(aid);
        st.selected_iface = Some(existing.clone());
        st.cad_ui.set_status(format!("This face already has the interface '{existing}'"), Severity::Info);
        return None;
    }
    let mut n = 1;
    while asset.interfaces.iter().any(|i| i.name == format!("face_{n}")) {
        n += 1;
    }
    let iface_name = format!("face_{n}");
    asset.interfaces.push(GeomInterfaceDef {
        name: iface_name.clone(),
        entity_kind: GeomEntityKind::Face,
        selectors: vec![GeomSelector::FaceName {
            name: face_name.to_string(),
            body: Some(body_name.to_string()),
            hint_point,
        }],
        surface_only: true,
        frame_axis: None,
        default_domain: None,
    });
    st.selected_asset = Some(aid);
    st.selected_iface = Some(iface_name.clone());
    st.resolved_key = 0;
    let msg = format!("Created interface '{iface_name}' on '{body_name}'");
    st.set_status(msg.clone());
    st.cad_ui.set_status(msg, Severity::Success);
    Some(iface_name)
}

/// Assigns a material to `body_name` of the active CAD document.
pub fn assign_material_to_body(
    st: &mut GeomEditorState,
    project: &mut Project,
    body_name: &str,
    material_id: &str,
    adopt_from_library: bool,
) -> bool {
    if adopt_from_library {
        omp::materials::adopt_package_material(&mut project.materials, &mut project.tables, material_id);
    }
    let Some(doc_id) = resolve_active_cad_doc_id(st, project) else {
        return false;
    };
    let Some(doc) = project.cad_document_mut(&doc_id) else {
        return false;
    };
    doc.edit_body_physics(body_name, |p| p.material_id = Some(material_id.to_string()));
    refresh_cached_bodies(st, project, false);
    sync_cad_document_bodies(project, &doc_id, &st.cad_ui.cached_bodies);
    st.set_status(format!("Assigned material '{material_id}' to '{body_name}'"));
    st.cad_ui
        .set_status(format!("Assigned material '{material_id}' to '{body_name}'"), Severity::Success);
    true
}

/// Gives the selected face a quarter of the element size of its geometry (half of its own size when it has one
/// already) and opens the Mesh stage.
pub fn refine_mesh_for_face(
    d: &mut Doc,
    body_name: &str,
    face_name: &str,
) -> bool {
    let Doc { project, geom_editor, .. } = d;
    refresh_cached_bodies(geom_editor, project, false);
    let hint_point = face_hint_point(&geom_editor.cad_ui.cached_bodies, body_name, face_name);
    let Some(aid) = ensure_body_asset(geom_editor, project, body_name) else {
        return false;
    };
    let Some(asset) = project.geometry_mut(aid) else {
        return false;
    };
    let dim = asset.dim;
    let sp = asset.mesh_spec.get_or_insert_with(|| default_mesh_spec(dim));
    sp.enabled = true;
    // The size that a preset gives depends on the geometry and is known after meshing: the size 0 means a quarter of it.
    let start = if sp.preset.is_some() { 0.0 } else { 0.25 * sp.size };
    let sizing = sp.ext.sizing.get_or_insert_with(omp::fe::sizing::SizingSpec::default);
    let is_face = |f: &omp::fe::sizing::FaceSize| {
        matches!(&f.face, GeomSelector::FaceName { name, .. } if name == face_name)
    };
    let mut already = false;
    match sizing.faces.iter_mut().find(|f| is_face(f)) {
        Some(f) if f.size > 0.0 => f.size *= 0.5,
        // the size that this stands for is not known here: the panel shows it
        Some(_) => already = true,
        None => sizing.faces.push(omp::fe::sizing::FaceSize {
            face: GeomSelector::FaceName {
                name: face_name.to_string(),
                body: Some(body_name.to_string()),
                hint_point,
            },
            size: start,
            tris: Vec::new(),
        }),
    }
    geom_editor.selected_asset = Some(aid);
    geom_editor.view_target = GeomViewTarget::Asset;
    geom_editor.stage = GeomEditorStage::MeshingInterfaces;
    geom_editor.step = GeomStep::Meshing;
    geom_editor.pick_mode = GeomPickMode::None;
    geom_editor.last_mesh_key.clear();
    geom_editor.mesh_failed = None;
    geom_editor.mesh_now = true;
    geom_editor.open_advanced = true;
    geom_editor.set_status(if already {
        "This face is refined already. Set its element size under Advanced meshing."
    } else {
        "Refining the mesh on the selected face. Its element size is under Advanced meshing."
    });
    d.geom_sub = GeomSubView::Mesh;
    true
}

/// Whether the Geometry `Design` stage will render SolidCraft's own CAD ribbon directly below OMP's
/// workspace tab bar (so OMP should collapse its command-groups row to avoid showing two stacked ribbons).
pub fn uses_embedded_cad_ribbon(d: &Doc, has_wgpu: bool) -> bool {
    if !has_wgpu
        || d.workspace != super::ribbon::Workspace::Geometry
        || !matches!(d.geom_sub, GeomSubView::Cad | GeomSubView::Sketch)
    {
        return false;
    }
    let effective_asset = d
        .geom_editor
        .selected_asset
        .filter(|&id| d.project.geometry(id).is_some())
        .or_else(|| {
            (d.geom_editor.view_target == GeomViewTarget::Asset)
                .then(|| d.project.geometries.first().map(|g| g.id))
                .flatten()
        });
    let is_legacy_design = d.geom_editor.view_target == GeomViewTarget::Asset
        && d.geom_editor.embedded_doc_id.is_none()
        && effective_asset
            .and_then(|id| d.project.geometry(id))
            .is_some_and(|g| g.cad_source.is_none());
    if is_legacy_design {
        return false;
    }
    if let Some(ed) = d.geom_editor.embedded_cad.as_ref() {
        return ed.has_wgpu();
    }
    let has_cad = resolve_active_cad_doc_id(&d.geom_editor, &d.project).is_some();
    let blank = d.project.geometries.is_empty() && d.project.assemblies.is_empty();
    has_cad || blank
}

/// Renders the Design stage viewport and invokes `draw_stage_strip` directly underneath the active
/// main ribbon:
/// - Native `EmbeddedCadEditor::ui_with_sub_ribbon` when a `CadDocument` (or blank scratch design)
///   is active and `wgpu` is available, placing the Geometry stage/part strip right below SolidCraft's
///   CAD ribbon and above its Browser, Timeline, and 3D viewport.
/// - Non-blocking warning banner + read-only software `View3D` preview when `!editor.has_wgpu()`,
///   with the stage/part strip directly below OMP's ribbon.
/// - Returns `false` (after drawing the stage/part strip) when no CAD document can be shown so the
///   caller can display the appropriate empty state.
pub fn show_design_viewport(
    ui: &mut egui::Ui,
    d: &mut Doc,
    render_state: Option<&RenderState>,
    part_label: &str,
    part_menu_open: bool,
    sub_ribbon_h: f32,
    draw_stage_strip: impl FnOnce(&mut egui::Ui, &mut Doc),
    out: &mut EditorOut,
) -> (bool, Option<(GeomEditorStage, GeomSubView)>, Option<egui::Rect>) {
    let dark = ui.visuals().dark_mode;
    let mut draw_strip = Some(draw_stage_strip);
    let active_doc_id = {
        let Doc { project, geom_editor, .. } = d;
        ensure_embedded_editor(geom_editor, project, render_state)
    };
    let blank = d.project.geometries.is_empty() && d.project.assemblies.is_empty();
    if active_doc_id.is_none() {
        if !blank || render_state.is_none() {
            if sub_ribbon_h > 0.0
                && let Some(f) = draw_strip.take()
            {
                f(ui, d);
            }
            return (false, None, None); // the caller shows the features of a geometry, or what to do next
        }
        if !d.geom_editor.cad_ui.scratch {
            load_editor(&mut d.geom_editor, None, render_state);
            d.geom_editor.cad_ui.scratch = true;
        }
    }

    if d.geom_editor.embedded_cad.as_ref().is_some_and(|ed| ed.has_wgpu()) {
        let mut requested_stage = None;
        let mut part_click = None;
        if let Some(mut ed) = d.geom_editor.embedded_cad.take() {
            let themed = ed.set_theme(&cad_theme(dark));
            debug_assert!(themed.is_ok(), "{themed:?}");
            ed.set_host_secondary_switcher(Some(HostSecondarySwitcher {
                name: part_label.to_string(),
                caption: "Part".to_string(),
                icon: "box".to_string(),
                tip: "Switch active CAD document, geometry part, or import a file".to_string(),
                open: part_menu_open,
            }));
            ed.ui_with_sub_ribbon(ui, sub_ribbon_h, |ui| {
                if let Some(f) = draw_strip.take() {
                    f(ui, d);
                }
            });
            requested_stage = ed.take_host_workspace_request().and_then(|id| match id.as_str() {
                "physics_setup" => Some((GeomEditorStage::AssemblyMaterials, GeomSubView::Assembly)),
                "interfaces_regions" => Some((GeomEditorStage::InterfacesRegions, GeomSubView::Interfaces)),
                "mesh" => Some((GeomEditorStage::MeshingInterfaces, GeomSubView::Mesh)),
                _ => None,
            });
            part_click = ed.take_host_secondary_switcher_click();
            let selection = ed.selection();
            d.geom_editor.embedded_cad = Some(ed);
            d.geom_editor.last_selection = selection;
        }
        // A drag changes the design with every frame; the model follows when it ends.
        let rev = d.geom_editor.embedded_cad.as_ref().map(|ed| ed.revision());
        if d.geom_editor.cad_ui.synced_rev != rev && !ui.input(|i| i.pointer.any_down()) {
            let undo_redo_sync = std::mem::take(&mut d.geom_editor.cad_ui.cad_undo_redo_sync);
            let synced = {
                let Doc { project, geom_editor, .. } = d;
                if geom_editor.cad_ui.scratch && !undo_redo_sync {
                    add_editor_document(geom_editor, project);
                }
                sync_embedded_to_project(geom_editor, project)
            };
            if synced {
                if undo_redo_sync {
                    // Reconcile `d.base` without pushing a forward snapshot onto `d.undo` / clearing `d.redo`.
                    omp::geom::sync::sync_geometries(&mut d.project);
                    omp::geom::sync::prune_dangling_geom_connections(&mut d.project);
                    d.touch();
                    d.base = d.project.clone();
                } else {
                    (d.geom_editor.cad_ui.model_edits, d.geom_editor.cad_ui.model_undone) = (0, 0);
                    out.changed = true;
                    out.discrete_commit = true;
                }
            }
        }
        return (true, requested_stage, part_click);
    }
    if sub_ribbon_h > 0.0
        && let Some(f) = draw_strip.take()
    {
        f(ui, d);
    }
    let Some(doc_id) = active_doc_id else { return (false, None, None) };

    // Software fallback when wgpu is unavailable (e.g. OMP_RENDERER=glow):
    egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| {
        let warn_col = theme::warn(dark);
        let warn_bg = warn_col.gamma_multiply(if dark { 0.16 } else { 0.12 });
        egui::Frame::new()
            .fill(warn_bg)
            .stroke(Stroke::new(1.0, warn_col.gamma_multiply(0.45)))
            .inner_margin(egui::Margin::symmetric(10, 5))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal_wrapped(|ui| {
                    icons::show(ui, ic::WARNING, 14.0, warn_col);
                    ui.label(
                        RichText::new("CAD can't be edited with this graphics driver. This is a view of the design; materials, interfaces and meshing still work.")
                            .small()
                            .color(warn_col),
                    );
                });
            });

        {
            let Doc { project, geom_editor, .. } = d;
            refresh_cached_bodies(geom_editor, project, true);
        }
        show_cad_software_preview(ui, d, &doc_id, dark);
    });
    (true, None, None)
}

/// Renders the software `View3D` preview of the active `CadDocument`'s cached bodies (used for both
/// the `!has_wgpu()` Design fallback and the Physics setup 3D viewport).
pub fn show_cad_software_preview(ui: &mut egui::Ui, d: &mut Doc, doc_id: &str, dark: bool) {
    let Doc { project, geom_editor, geom_sub, .. } = d;
    refresh_cached_bodies(geom_editor, project, true);
    if geom_editor.cad_ui.cached_bodies.is_empty() || geom_editor.cad_ui.cached_sw_preview.is_none() {
        if geom_editor.stage == GeomEditorStage::SketchCad {
            let avail = ui.available_rect_before_wrap();
            ui.painter().rect_filled(avail, 0.0, theme::vp_bg(dark));
            ui.scope_builder(egui::UiBuilder::new().max_rect(avail), |ui| {
                ui.vertical_centered(|ui| {
                    ui.add_space((avail.height() * 0.34).max(16.0));
                    icons::show(ui, ic::CUBE, 32.0, theme::ink_muted(dark));
                    ui.add_space(6.0);
                    ui.label(theme::semibold("Empty CAD document"));
                    ui.label(RichText::new("Import a CAD file or a mesh/geometry file to begin.").small().weak());
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        let gap = 8.0;
                        let total_w = 276.0_f32.min(ui.available_width());
                        let pad = ((ui.available_width() - total_w) * 0.5).max(0.0);
                        ui.add_space(pad);
                        if ui.add(icons::button(ic::IMPORT, "Import CAD file…")).clicked() {
                            let id = egui::Id::unique("omp_cad_cmd");
                            ui.ctx().data_mut(|m| m.insert_temp(id, "file.import".to_string()));
                        }
                        ui.add_space(gap);
                        if ui.add(icons::button(ic::IMPORT, "Import as geometry…")).clicked() {
                            let id = egui::Id::unique("omp_cad_cmd");
                            ui.ctx().data_mut(|m| m.insert_temp(id, "geom.import_file".to_string()));
                        }
                    });
                });
            });
        } else if super::viewkit::empty_state_cta(
            ui,
            ic::CUBE,
            "Empty CAD document",
            "Create geometry or import a CAD file in Design.",
            Some("Go to Design"),
        ) {
            *geom_sub = GeomSubView::Cad;
            geom_editor.stage = GeomEditorStage::SketchCad;
        }
        return;
    }

    let rect = geom_nav::viewport_rect(ui);
    let nav_bounds = geom_editor.cad_ui.cached_sw_bounds;
    if (geom_editor.fit_requested || !geom_editor.view3d.fitted)
        && let Some(b) = nav_bounds
    {
        geom_nav::fit(&mut geom_editor.view3d, b);
        geom_editor.fit_requested = false;
    }

    let tint = |material: Option<&str>| {
        let app = omp::materials::resolve_appearance(&project.materials, material.unwrap_or("steel_s355"));
        let alpha = (app.opacity.clamp(0.15, 1.0) * 255.0).round() as u8;
        Color32::from_rgba_unmultiplied(app.color[0], app.color[1], app.color[2], alpha)
    };
    let doc = project.cad_document(doc_id);
    let base_color = tint(doc.and_then(|d| d.default_material_id.as_deref()));
    let face_colors: Vec<(u32, Color32)> = geom_editor
        .cad_ui
        .cached_bodies
        .iter()
        .zip(&geom_editor.cad_ui.cached_sw_body_faces)
        .flat_map(|(b, &(a, e))| {
            let color = tint(doc.and_then(|d| d.body_material(&b.name)));
            (a..e).map(move |f| (f, color))
        })
        .collect();

    // Highlight currently selected face(s) from `last_selection`
    let mut hl_faces: Vec<u32> = Vec::new();
    if let Some(ref preview) = geom_editor.cad_ui.cached_sw_preview {
        for (body, fname) in &geom_editor.last_selection.faces {
            let range = geom_editor
                .cad_ui
                .cached_bodies
                .iter()
                .position(|b| &b.name == body)
                .and_then(|i| geom_editor.cad_ui.cached_sw_body_faces.get(i));
            if let Some(&(a, b)) = range
                && let Some(names) = preview.face_names.get(a as usize..b as usize)
                && let Some(k) = names.iter().position(|n| n == fname)
            {
                hl_faces.push(a + k as u32);
            }
        }
    }

    // Joint axis overlays for Physics setup
    let mut lines3d = Vec::new();
    let mut points = Vec::new();
    if geom_editor.stage == GeomEditorStage::AssemblyMaterials && !geom_editor.cad_ui.cached_joints.is_empty() {
        let diag = nav_bounds
            .map(|(lo, hi)| omp::fe::geom::dist(lo, hi))
            .filter(|x| x.is_finite() && *x > 1e-6)
            .unwrap_or(0.2);
        let ax_len = (diag * 0.22).clamp(0.015, 0.5);
        let jcol = theme::accent(dark);
        for j in &geom_editor.cad_ui.cached_joints {
            if j.suppressed {
                continue;
            }
            let o = j.origin_m;
            let a = omp::fe::geom::unit(j.axis);
            let tip = [o[0] + a[0] * ax_len, o[1] + a[1] * ax_len, o[2] + a[2] * ax_len];
            points.push((o, jcol, 5.5));
            lines3d.push((o, tip, jcol));
        }
    }

    geom_editor.view3d.ext_nav = true;
    geom_editor.nav.left_is_pick = false;
    geom_nav::begin(ui, &mut geom_editor.view3d, &mut geom_editor.nav, rect, nav_bounds, false);
    let empty_snap = Snapshot::default();
    let mut ev = {
        let cad_prev = geom_editor.cad_ui.cached_sw_preview.as_ref().map(|preview| CadPreview {
            mesh: preview,
            base_color,
            face_colors: &face_colors,
            highlight_faces: &hl_faces,
            highlight_edges: &[],
            highlight_vertices: &[],
            pick_mode: Some(PickEntityKind::Face),
            show_edges: geom_editor.show_edges,
            show_vertices: false,
        });
        let opts = DrawOpts {
            cad_preview: cad_prev.as_ref(),
            lines3d,
            points,
            bounds: nav_bounds,
            hint: Some(format!(
                "{} · Click a face: select",
                super::viewkit::nav_hint(super::viewkit::NavMode::Geometry)
            )),
            ..Default::default()
        };
        geom_editor.view3d.show(ui, &[], &empty_snap, &opts)
    };
    let sel = &geom_editor.last_selection;
    let cad_ui = &geom_editor.cad_ui;
    // picked faces, otherwise the picked bodies
    let picked = || {
        let preview = cad_ui.cached_sw_preview.as_ref();
        if let Some(preview) = preview.filter(|_| !hl_faces.is_empty()) {
            return geom_nav::face_bounds(preview, &hl_faces);
        }
        let bodies = cad_ui.cached_bodies.iter().filter(|b| sel.bodies.contains(&b.name));
        let verts: Vec<[f64; 3]> = bodies.flat_map(|b| b.verts_m.iter().copied()).collect();
        geom_nav::verts_bounds(&verts)
    };
    let any = !hl_faces.is_empty() || !sel.bodies.is_empty();
    let picked: &dyn Fn() -> Option<Bounds> = &picked;
    geom_nav::finish(ui, &mut geom_editor.view3d, &mut geom_editor.nav, rect, nav_bounds, any.then_some(picked));
    if geom_editor.nav.claimed() {
        ev.clicked = None;
        ev.clicked_sub = None;
        ev.clicked_empty = false;
    }

    // Clicking a face updates `last_selection` so contextual face quick actions work seamlessly.
    if ev.clicked.is_some()
        && let Some(sub) = ev.clicked_sub
        && sub.kind == PickEntityKind::Face
        && let Some(bi) = geom_editor
            .cad_ui
            .cached_sw_body_faces
            .iter()
            .position(|&(a, b)| sub.index >= a && sub.index < b)
        && let Some(body) = geom_editor.cad_ui.cached_bodies.get(bi)
    {
        let local_f = (sub.index - geom_editor.cad_ui.cached_sw_body_faces[bi].0) as usize;
        let fname = body
            .face_names
            .get(local_f)
            .filter(|s| !s.is_empty())
            .cloned()
            .unwrap_or_else(|| unnamed_face(local_f));
        geom_editor.cad_ui.selected_body_name = Some(body.name.clone());
        geom_editor.last_selection.bodies = vec![body.name.clone()];
        geom_editor.last_selection.faces = vec![(body.name.clone(), fname)];
    } else if ev.clicked_empty {
        geom_editor.last_selection.faces.clear();
    }
}

/// "3 joints", "1 joint".
fn count(n: usize, what: &str) -> String {
    format!("{n} {what}{}", if n == 1 { "" } else { "s" })
}

/// Asks whether "Convert to model" adds to the model or replaces it. An empty model needs no question.
/// Returns `Some(Some(mode))` when confirmed, `Some(None)` when cancelled, or `None` while open.
pub fn show_unified_convert_modal(
    ctx: &egui::Context,
    id_salt: &str,
    source_name: &str,
    [n_bodies, n_joints, n_motors]: [usize; 3],
    project: &Project,
    mode: &mut ConvertMode,
) -> Option<Option<ConvertMode>> {
    if project.components.is_empty() {
        return Some(Some(ConvertMode::Append));
    }
    let mut decision: Option<Option<ConvertMode>> = None;
    let dark = ctx.theme() == egui::Theme::Dark;
    let accent_bg = theme::solid_accent_bg(dark);
    let accent_fg = theme::on_solid(accent_bg);
    let closed =
        super::detach::styled_modal(ctx, ("omp_unified_convert_modal", id_salt), "Convert to model", 440.0, |ui| {
            let mut parts = vec![count(n_bodies, "body").replace("bodys", "bodies")];
            if n_joints > 0 {
                parts.push(count(n_joints, "joint"));
            }
            if n_motors > 0 {
                parts.push(count(n_motors, "motor"));
            }
            ui.label(format!("{source_name}: {}", parts.join(", ")));
            ui.add_space(8.0);
            ui.radio_value(mode, ConvertMode::Append, "Add to the model");
            ui.label(
                RichText::new("Updates the bodies and joints that came from this design before. Everything else stays.")
                    .small()
                    .weak(),
            );
            ui.add_space(4.0);
            ui.radio_value(mode, ConvertMode::Replace, "Replace the model");
            ui.label(
                RichText::new(format!(
                    "Removes the {} and {} on the model map, and the cases.",
                    count(project.components.len(), "component"),
                    count(project.connections.len(), "connection")
                ))
                .small()
                .weak(),
            );
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                let btn_lbl = match *mode {
                    ConvertMode::Replace => "Replace",
                    ConvertMode::Append => "Add",
                };
                if ui.add(egui::Button::new(theme::semibold(btn_lbl).color(accent_fg)).fill(accent_bg)).clicked() {
                    decision = Some(Some(*mode));
                }
                if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    decision = Some(None);
                }
                ui.label(RichText::new("You can undo this.").small().weak());
            });
        });
    if closed && decision.is_none() {
        decision = Some(None);
    }
    decision
}

/// Applies `ConvertMode::Replace` or `ConvertMode::Append` for a `CadDocument` onto `project`.
pub fn apply_cad_doc_conversion(
    doc: &CadDocument,
    project: &mut Project,
    mode: ConvertMode,
    geom_editor_asset: &mut Option<u32>,
) -> Result<String, String> {
    let (mut converted, notes) = convert_cad_document_with_notes(doc, project)?;
    let left_out = if notes.is_empty() { String::new() } else { format!(". {}", notes.join(" ")) };
    keep_geometry_setup(&mut converted, project);
    let n_comp = converted.components.len();
    let n_conn = converted.connections.len();
    match mode {
        ConvertMode::Replace => {
            project.components = converted.components;
            project.connections = converted.connections;
            project.geometries = converted.geometries;
            project.materials = converted.materials;
            project.tables = converted.tables;
            project.cases = converted.cases;
            *project = omp::demos::layout::arrange(std::mem::take(project));
            *geom_editor_asset = project.geometries.first().map(|g| g.id);
            Ok(format!(
                "Replaced the model by '{}': {}, {}{left_out}",
                doc.name,
                count(n_comp, "component"),
                count(n_conn, "connection")
            ))
        }
        ConvertMode::Append => {
            append_project(project, converted, geom_editor_asset);
            Ok(format!(
                "'{}' is in the model: {}, {}{left_out}",
                doc.name,
                count(n_comp, "component"),
                count(n_conn, "connection")
            ))
        }
    }
}

/// Carries the interfaces, regions, mesh settings and node edits that `project` has for a CAD body over to the geometry
/// of the same body in `converted`.
fn keep_geometry_setup(converted: &mut Project, project: &Project) {
    for g in &mut converted.geometries {
        let Some(old) = project.geometries.iter().find(|o| o.cad_source.is_some() && o.cad_source == g.cad_source) else {
            continue;
        };
        for i in &old.interfaces {
            if !g.interfaces.iter().any(|k| k.name == i.name) {
                g.interfaces.push(i.clone());
            }
        }
        if old.mesh_spec.is_some() {
            g.mesh_spec = old.mesh_spec.clone();
        }
        g.node_overrides = old.node_overrides.clone();
    }
}

/// Adds `c` at `pos` and returns its id.
fn insert_component(project: &mut Project, mut c: omp::model::Component, pos: [f32; 2]) -> u32 {
    let id = project.add(&c.kind, pos);
    let taken = |n: &str| project.components.iter().any(|p| p.id != id && p.name == n);
    if taken(&c.name) {
        let mut n = 2;
        while taken(&format!("{} {n}", c.name)) {
            n += 1;
        }
        c.name = format!("{} {n}", c.name);
    }
    let mut placeholder = None;
    if let Some(dst) = project.comp_mut(id) {
        placeholder = dst.geom.as_ref().map(|g| g.asset_id);
        *dst = omp::model::Component { id, pos, ..c };
    }
    // a new component comes with a geometry of its own, which `c` does not use
    if let Some(g) = placeholder
        && !project.components.iter().any(|p| p.geom.as_ref().is_some_and(|r| r.asset_id == g))
    {
        project.remove_geometry(g);
    }
    id
}

/// `(design, joint, is the motor of the joint)` of a component that stands for a joint of a CAD design.
fn cad_joint(c: &omp::model::Component) -> Option<(&str, &str, bool)> {
    let link = c.cad_link.as_ref()?;
    Some((&link.assembly_id, link.joint_id.as_deref()?, c.kind.starts_with("motor_")))
}

/// `pos`, or the first place below it that is clear of the other components on the model map.
fn free_place(project: &Project, mut pos: [f32; 2]) -> [f32; 2] {
    while project.components.iter().any(|c| (c.pos[0] - pos[0]).abs() < 100.0 && (c.pos[1] - pos[1]).abs() < 110.0) {
        pos[1] += 40.0;
    }
    pos
}

/// Takes over from `new` what the design says about component `id`. Attributes that the design leaves at their default
/// keep the value they have in the model.
fn update_component(project: &mut Project, id: u32, new: omp::model::Component) {
    let def = omp::library::def(&new.kind);
    let Some(c) = project.comp_mut(id) else { return };
    // a body that was set up by hand and only shows the design takes over its mass and whether it is fixed, where the
    // model doesn't say so itself; contact, pose and material stay, also when they are at their defaults
    let by_hand = c.cad_link.is_none();
    let keeps_mass = c.has_given_mass() || c.material.is_some();
    for (k, v) in new.params {
        let default = def.and_then(|d| d.params.iter().find(|p| p.key == k)).map(|p| &p.default);
        if by_hand {
            let was_set = c.params.get(&k).is_some_and(|old| Some(old) != default);
            let of_mass = matches!(k.as_str(), "mass_mode" | "mass" | "density" | "com" | "inertia" | "inertia_xy");
            if was_set || !(k == "fixed" || (of_mass && !keeps_mass)) {
                continue;
            }
        }
        if default != Some(&v) || k == "fixed" {
            c.params.insert(k, v);
        }
    }
    c.material = if by_hand { c.material.take().or(new.material) } else { new.material.or(c.material.take()) };
}

/// Adds the components, connections, geometries, materials, tables and case parameters of `add` to `project`, below what
/// is on the model map. A CAD body that `project` already shows as a geometry is not added again.
fn append_project(project: &mut Project, add: Project, geom_editor_asset: &mut Option<u32>) {
    let was_empty = project.components.is_empty();
    let add = omp::demos::layout::arrange(add);
    let base_y = project.components.iter().map(|c| c.pos[1]).fold(80.0f32, f32::max)
        + if project.components.is_empty() { 0.0 } else { 140.0 };
    let min_new_y = add.components.iter().map(|c| c.pos[1]).fold(f32::INFINITY, f32::min);
    let dy = if min_new_y.is_finite() { base_y - min_new_y } else { 0.0 };

    for m in add.materials {
        if project.material(&m.id).is_none() {
            project.materials.push(m);
        }
    }
    for t in add.tables {
        if !project.tables.iter().any(|k| k.name == t.name) {
            project.tables.push(t);
        }
    }
    let (n_add, n_cases) = (add.cases.cases.len(), project.cases.cases.len());
    let active = add.cases.cases.iter().position(|c| c.active).unwrap_or(0);
    for mut p in add.cases.params {
        if project.cases.params.iter().any(|k| k.name == p.name) {
            continue;
        }
        let v = p.values.get(active).or(p.values.first()).copied().unwrap_or(0.0);
        if n_add != n_cases {
            p.values = vec![v; n_cases];
        }
        project.cases.params.push(p);
    }
    let mut geom_map: BTreeMap<u32, u32> = BTreeMap::new();
    for mut g in add.geometries {
        let old_id = g.id;
        let shown = project.geometries.iter_mut().find(|o| o.cad_source.is_some() && o.cad_source == g.cad_source);
        if let Some(shown) = shown {
            // `keep_geometry_setup` put everything the shown geometry has into `g`
            g.id = shown.id;
            g.name = shown.name.clone();
            geom_map.insert(old_id, shown.id);
            *shown = g;
            continue;
        }
        g.name = project.unique_geometry_name(&g.name);
        geom_map.insert(old_id, project.add_geometry(g));
    }
    let mut comp_map: BTreeMap<u32, u32> = BTreeMap::new();
    let mut reconnect: Vec<omp::model::Connection> = Vec::new();
    let designs: Vec<String> =
        add.components.iter().filter_map(|c| c.cad_link.as_ref()).map(|l| l.assembly_id.clone()).collect();
    // where the design's own layout lies on the model map, known from the first component that is there already
    let mut shift: Option<[f32; 2]> = None;
    // bodies first: a joint is known by its name and the bodies that it connects
    let (bodies, others): (Vec<_>, Vec<_>) = add.components.into_iter().partition(|c| c.geom.is_some());
    for mut c in bodies.into_iter().chain(others) {
        let old_id = c.id;
        if let Some(gr) = &mut c.geom
            && let Some(&mapped) = geom_map.get(&gr.asset_id)
        {
            gr.asset_id = mapped;
        }
        let known = project.components.iter().find(|p| match (&p.geom, &c.geom) {
            (Some(a), Some(b)) => a.asset_id == b.asset_id,
            // the same joint of the design, or its motor, also under another name
            (None, None) => cad_joint(p).is_some_and(|(asm, joint, motor)| {
                cad_joint(&c).is_some_and(|(a, j, m)| {
                    (j, m) == (joint, motor)
                        && (a == asm
                            || project.connections.iter().any(|k| {
                                let moved = |id: u32| comp_map.values().any(|&v| v == id);
                                (k.a.comp == p.id && moved(k.b.comp)) || (k.b.comp == p.id && moved(k.a.comp))
                            }))
                })
            }),
            _ => false,
        });
        // one ground serves all designs
        let known = known.or_else(|| project.components.iter().find(|p| c.kind == "ground" && p.kind == "ground"));
        if let Some((id, same_kind, pos)) = known.map(|p| (p.id, p.kind == c.kind, p.pos)) {
            if c.kind != "ground" {
                shift.get_or_insert([pos[0] - c.pos[0], pos[1] - c.pos[1]]);
            }
            if same_kind {
                update_component(project, id, c);
                comp_map.insert(old_id, id);
                continue;
            }
            // simulated as something else now: takes the place and the connections of the old component
            reconnect.extend(project.connections.iter().filter(|k| k.a.comp == id || k.b.comp == id).cloned());
            project.remove(id);
            let new_id = insert_component(project, c, pos);
            for k in &mut reconnect {
                for end in [&mut k.a, &mut k.b] {
                    if end.comp == id {
                        end.comp = new_id;
                    }
                }
            }
            comp_map.insert(old_id, new_id);
            continue;
        }
        let pos = match shift {
            Some([sx, sy]) => free_place(project, [c.pos[0] + sx, c.pos[1] + sy]),
            None => [c.pos[0], c.pos[1] + dy],
        };
        let new_id = insert_component(project, c, pos);
        comp_map.insert(old_id, new_id);
    }
    let joined = |p: &Project, a: &omp::model::InterfaceRef, b: &omp::model::InterfaceRef| {
        p.connections.iter().any(|k| (&k.a == a && &k.b == b) || (&k.a == b && &k.b == a))
    };
    // a joint leaves the bodies of the design that it no longer connects
    let wanted: Vec<_> = add
        .connections
        .iter()
        .filter_map(|cn| {
            let (a, b) = (*comp_map.get(&cn.a.comp)?, *comp_map.get(&cn.b.comp)?);
            Some(((a, cn.a.interface.clone()), (b, cn.b.interface.clone())))
        })
        .collect();
    let from_design: Vec<u32> = comp_map.values().copied().collect();
    let joints: Vec<u32> = project.components.iter().filter(|c| cad_joint(c).is_some()).map(|c| c.id).collect();
    project.connections.retain(|k| {
        let (a, b) = ((k.a.comp, k.a.interface.clone()), (k.b.comp, k.b.interface.clone()));
        let own = [a.0, b.0].iter().all(|c| from_design.contains(c)) && (joints.contains(&a.0) || joints.contains(&b.0));
        !own || wanted.iter().any(|(x, y)| (x, y) == (&a, &b) || (x, y) == (&b, &a))
    });
    for mut cn in add.connections {
        if let (Some(&a), Some(&b)) = (comp_map.get(&cn.a.comp), comp_map.get(&cn.b.comp)) {
            (cn.a.comp, cn.b.comp) = (a, b);
            if !joined(project, &cn.a, &cn.b) {
                let _ = project.connect_auto((a, &cn.a.interface), (b, &cn.b.interface));
            }
        }
    }
    for k in reconnect {
        if !joined(project, &k.a, &k.b) {
            let _ = project.connect_auto((k.a.comp, &k.a.interface), (k.b.comp, &k.b.interface));
        }
    }
    // joints and motors that the design no longer has
    let gone: Vec<u32> = project
        .components
        .iter()
        .filter(|c| !comp_map.values().any(|&id| id == c.id))
        .filter(|c| cad_joint(c).is_some_and(|(asm, ..)| designs.iter().any(|d| d == asm)))
        .map(|c| c.id)
        .collect();
    for id in gone {
        project.remove(id);
    }
    if was_empty {
        *project = omp::demos::layout::arrange(std::mem::take(project));
    }
    if geom_editor_asset.is_none() {
        *geom_editor_asset = geom_map.values().next().copied();
    }
}

/// Applies `ConvertMode::Replace` or `ConvertMode::Append` for a legacy `omp_cad::AssemblyAsset`.
pub fn apply_assembly_conversion(
    asm: &omp_cad::AssemblyAsset,
    project: &mut Project,
    mode: ConvertMode,
    geom_editor_asset: &mut Option<u32>,
) -> Result<String, String> {
    let mats = project.materials.clone();
    match mode {
        ConvertMode::Replace => {
            let rep = cad_bridge::convert_assembly_to_project(asm, &mats, &ConvertOptions::default())?;
            project.components = rep.project.components;
            project.connections = rep.project.connections;
            project.geometries = rep.project.geometries;
            project.materials = rep.project.materials;
            project.cases = rep.project.cases;
            *geom_editor_asset = project.geometries.first().map(|g| g.id);
            Ok(format!(
                "Replaced model with '{}': {} bodies, {} joints, {} motors (Grübler DOF M = {}). Undo restores the previous model.",
                asm.name, rep.bodies_created, rep.joints_created, rep.motors_created, rep.migration.grubler_dof
            ))
        }
        ConvertMode::Append => {
            let rep = cad_bridge::convert_assembly_to_project(asm, &mats, &ConvertOptions::default())?;
            append_project(project, rep.project, geom_editor_asset);
            Ok(format!(
                "Added '{}' to the model: {} bodies, {} joints, {} motors (Grübler DOF M = {}).",
                asm.name, rep.bodies_created, rep.joints_created, rep.motors_created, rep.migration.grubler_dof
            ))
        }
    }
}

/// Shows the "Convert to model" dialog for the active `CadDocument`.
pub fn show_cad_convert_modal(ctx: &egui::Context, d: &mut Doc, out: &mut EditorOut) {
    if !d.geom_editor.cad_ui.confirm_convert {
        return;
    }
    let Some(doc_id) = resolve_active_cad_doc_id(&d.geom_editor, &d.project) else {
        d.geom_editor.cad_ui.confirm_convert = false;
        return;
    };
    let Some(doc_clone) = d.project.cad_document(&doc_id).cloned() else {
        d.geom_editor.cad_ui.confirm_convert = false;
        return;
    };
    let n_bodies = d.geom_editor.cad_ui.cached_bodies.len();
    let n_joints = d.geom_editor.cad_ui.cached_joints.iter().filter(|j| !j.suppressed).count();
    let n_motors = doc_clone.joint_motors.len();

    if let Some(choice) = show_unified_convert_modal(
        ctx,
        "cad_doc",
        &doc_clone.name,
        [n_bodies, n_joints, n_motors],
        &d.project,
        &mut d.geom_editor.cad_ui.convert_mode,
    ) {
        d.geom_editor.cad_ui.confirm_convert = false;
        if let Some(mode) = choice {
            let Doc { project, geom_editor, .. } = d;
            persist_embedded_to_project(geom_editor, project);
            let latest_doc = project.cad_document(&doc_id).cloned().unwrap_or(doc_clone);
            match apply_cad_doc_conversion(&latest_doc, project, mode, &mut geom_editor.selected_asset) {
                Ok(msg) => {
                    geom_editor.cad_ui.set_status(msg.clone(), Severity::Success);
                    d.messages.push((false, msg));
                    d.canvas.fit_request = true;
                    out.changed = true;
                    out.discrete_commit = true;
                }
                Err(e) => {
                    let msg = format!("Convert to model failed: {e}");
                    geom_editor.cad_ui.set_status(msg.clone(), Severity::Error);
                    d.messages.push((true, msg));
                }
            }
        }
    }
}

/// Simulation prep: defeature small faces and fillets on `body` into a new `GeometryAsset`.
pub fn run_prep_defeature(
    body: &BodyTessSi,
    min_area: f64,
    max_fillet_r: f64,
    mat_id: Option<&str>,
    project: &mut Project,
) -> Result<String, String> {
    let solid = solidcraft_bridge::body_to_evaluated_solid(body);
    let (clean, rep) = omp_cad::defeature_solid(&solid, min_area, max_fillet_r, 10.0);
    let part = omp_cad::CadPart::new(
        format!("{}_defeatured", body.name),
        format!("{} (defeatured)", body.name),
    );
    let asset = cad_bridge::solid_to_geometry_asset(&part, &clean, mat_id);
    let gid = project.add_geometry(asset);
    Ok(format!(
        "Defeature '{}': {} small faces, {} fillets, {} slivers removed (watertight={}) -> geometry #{gid}",
        body.name, rep.removed_small_faces, rep.removed_fillet_faces, rep.removed_sliver_tris, rep.heal.is_watertight
    ))
}

/// Simulation prep: extract shell mid-surface from thin-walled `body` into a new 2D `GeometryAsset`.
pub fn run_prep_midsurface(
    body: &BodyTessSi,
    max_thickness: f64,
    mat_id: Option<&str>,
    project: &mut Project,
) -> Result<String, String> {
    let solid = solidcraft_bridge::body_to_evaluated_solid(body);
    let ms = omp_cad::extract_midsurface(&solid, max_thickness)?;
    let part = omp_cad::CadPart::new(
        format!("{}_midsurface", body.name),
        format!("{} Midsurface", body.name),
    );
    let asset = cad_bridge::midsurface_to_geometry_asset(&part, &ms, mat_id);
    let gid = project.add_geometry(asset);
    Ok(format!(
        "Midsurface '{}': {} pairs, {} shell tris, mean t={:.4} m -> geometry #{gid}",
        body.name, ms.pair_count, ms.tris.len(), ms.mean_thickness
    ))
}

/// Simulation prep: extract 1D beam centerline from slender `body` into a new 1D `GeometryAsset`.
pub fn run_prep_beam(body: &BodyTessSi, project: &mut Project) -> Result<String, String> {
    let solid = solidcraft_bridge::body_to_evaluated_solid(body);
    let bm = omp_cad::extract_beam_centerline(&solid)?;
    let created = if bm.centerline.len() >= 2 {
        let p_start = bm.centerline[0];
        let p_end = *bm.centerline.last().unwrap_or(&p_start);
        let pts: Vec<omp::geom::ParamV3> = bm.centerline.iter().map(|&pt| omp::geom::v3_num(pt)).collect();
        let asset_name = format!("{} Beam Centerline", body.name);
        let asset = GeometryAsset {
            id: 1,
            name: asset_name.clone(),
            dim: GeomDim::D1,
            features: vec![omp::geom::GeomFeature {
                id: 1,
                name: asset_name,
                enabled: true,
                op: omp::geom::BoolOpOrMod::Union,
                region: None,
                shape: omp::geom::GeomOp::Polyline { pts, closed: false },
            }],
            interfaces: vec![
                GeomInterfaceDef {
                    name: "start".into(),
                    entity_kind: GeomEntityKind::Point,
                    selectors: vec![GeomSelector::Nearest { point: p_start }],
                    surface_only: true,
                    frame_axis: Some(bm.principal_axis),
                    default_domain: None,
                },
                GeomInterfaceDef {
                    name: "end".into(),
                    entity_kind: GeomEntityKind::Point,
                    selectors: vec![GeomSelector::Nearest { point: p_end }],
                    surface_only: true,
                    frame_axis: Some(bm.principal_axis),
                    default_domain: None,
                },
            ],
            mesh_spec: Some(omp::geom::MeshSpec {
                size: (bm.length / 10.0).clamp(1e-3, 0.2),
                ..omp::geom::MeshSpec::default_for(GeomDim::D1)
            }),
            next_feature_id: 2,
            ..Default::default()
        };
        let gid = project.add_geometry(asset);
        format!(" -> geometry #{gid}")
    } else {
        String::new()
    };
    Ok(format!(
        "Beam '{}': L={:.4} m, A={:.3e} m², Iyy={:.3e}, Izz={:.3e}{created}",
        body.name, bm.length, bm.area, bm.i_yy, bm.i_zz
    ))
}

/// Simulation prep: extract negative fluid enclosure volume around `body`.
pub fn run_prep_fluid(body: &BodyTessSi, pad: [f64; 3], project: &mut Project) -> Result<String, String> {
    let solid = solidcraft_bridge::body_to_evaluated_solid(body);
    let fv = omp_cad::extract_fluid_volume(
        &solid,
        omp_cad::FluidVolumeMode::Enclosure { pad_neg: pad, pad_pos: pad },
    )?;
    let part = omp_cad::CadPart::new(format!("{}_fluid", body.name), format!("{} Fluid", body.name));
    let asset = cad_bridge::solid_to_geometry_asset(&part, &fv, None);
    let gid = project.add_geometry(asset);
    Ok(format!(
        "Fluid enclosure '{}': {} fluid tris (pad {:?} m) -> geometry #{gid}",
        body.name, fv.tris.len(), pad
    ))
}
