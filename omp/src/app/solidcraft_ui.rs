//! Embedded CAD workspace inside OMP's Geometry Editor.
//!
//! Renders the CAD top ribbon (`solidcraft-ui-kit::ribbon`) with all canonical
//! tabs and expandable section dropdown menus, keyboard shortcuts (`S`, `L`, `R`, `C`, `D`, `E`,
//! `V`, `F`, `H`, `J`, `M`, `P`, `I`, `Ctrl+Z/Y`, `Esc`, `F6`, `1`–`7`, `Shift+K`), the bottom
//! feature timeline (`solidcraft-ui-kit::history_bar`, one per part: marker drag, click to select,
//! double-click to edit, right-click suppress / delete, drag to reorder), a CAD-style
//! floating Part Tree overlay, floating command/edit/material/appearance/parameter dialogs, and
//! the live `solidcore` B-rep 3D viewport with CAD navigation (`geom_nav`) — tightly
//! integrated with OMP's unified materials & `MaterialAppearance`, `CaseSetup` geometric parameter
//! exposure & live rebuild, assembly joints as OMP constraints + Mate Migration Wizard,
//! simulation prep, and one-click Convert to OMP Model.

use super::doc::Doc;
use super::geom_cmd_form::{CmdForm, FormCtx};
use super::geom_editor::{
    EditorOut, GeomEditorStage, GeomPickMode, GeomStep, GeomViewTarget, PendingDeleteModal, asset_consumers,
    default_mesh_spec, eval_assembly_solids, feature_templates, geom_op_name, used_by_and_bind_ui,
};
use super::geom_nav::{self, Bounds, NavState};
use super::icons::{self, ui as ic};
use super::numfield;
use super::theme;
use super::view3d::View3D;
use super::viewkit;
use eframe::egui::{self, Color32, CornerRadius, RichText, Stroke, StrokeKind, pos2, vec2};
use omp::geom::cad_bridge::{self, ConvertOptions};
use omp::geom::solidcraft_bridge;
use omp::geom::{GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeometryAsset, RegionTag};
use omp::materials::{self, MaterialAppearance, MaterialState};
use omp::model::Project;
use serde_json::{Value, json};
use solidcraft_embed::theme::Tokens as ScTokens;
use solidcraft_embed::ui_kit::{Row as ScTreeRow, tree_row as sc_tree_row};
use solidcraft_embed::{
    BodyTessSi, M_TO_MM, SolidCraftAction, SolidCraftHost, SolidCraftRibbonState, ViewShortcut, draw_command_palette,
    draw_timeline_bar, draw_top_ribbon, handle_shortcuts, reorder_position,
};
use std::collections::{BTreeMap, BTreeSet};
use std::hash::{Hash, Hasher};

/// Mode selected in the unified "Convert to OMP Model" modal.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ConvertMode {
    #[default]
    Replace,
    Append,
}

/// Cached resolved material entry for searchable Stage 1 & Stage 2 material pickers.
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

/// A user-saved camera viewpoint in the CAD viewport (`VIEW / VIEWS`).
#[derive(Clone, Debug)]
pub struct SavedNamedView {
    pub name: String,
    pub yaw: f64,
    pub pitch: f64,
    pub dist: f64,
    pub target: [f64; 3],
    pub ortho: bool,
}

/// Persistent state for the embedded SolidCraft CAD workspace inside OMP's Geometry Editor.
///
/// `host` is the part being edited; every other open part waits in `parked` with its own CAD
/// document, so each part keeps its own feature timeline, parameters and undo history.
#[allow(dead_code)]
pub struct SolidCraftWorkspace {
    pub host: SolidCraftHost,
    /// Name of the part in `host` (also the name of its project assembly when synced).
    pub part_name: String,
    /// The other open parts: name and document.
    pub parked: Vec<(String, SolidCraftHost)>,
    pub ribbon: SolidCraftRibbonState,
    pub nav: NavState,
    pub cached_rev: u64,
    pub cached_preview: Option<omp::geom::PreviewMesh>,
    pub cached_bodies: Vec<BodyTessSi>,
    /// Face-id range `[first, end)` of each cached body inside `cached_preview` (empty when hidden).
    pub body_faces: Vec<(u32, u32)>,
    /// Bounds of the visible bodies (Fit all).
    pub bounds: Option<Bounds>,
    pub hidden_bodies: BTreeSet<String>,
    pub selected_body: usize,
    pub material_id: String,
    pub status_msg: String,
    pub status_is_err: bool,
    // Contextual tool form values (SI metres / degrees for OMP consistency)
    pub box_dims_m: [f64; 3],
    pub box_center_m: [f64; 3],
    pub cyl_r_m: f64,
    pub cyl_h_m: f64,
    pub cyl_center_m: [f64; 3],
    pub sphere_r_m: f64,
    pub sphere_center_m: [f64; 3],
    pub extrude_dist_m: f64,
    pub revolve_deg: f64,
    pub fillet_r_m: f64,
    pub chamfer_d_m: f64,
    pub shell_t_m: f64,
    pub hole_r_m: f64,
    pub hole_d_m: f64,
    pub bool_op: String,
    pub move_mm: [f64; 3],
    pub move_copy: bool,
    // Sketch tool inputs (mm in active sketch)
    pub sketch_plane: String,
    pub sk_rect: [f64; 4],
    pub sk_circle: [f64; 3],
    pub sk_line: [f64; 4],
    // Parameter editor inputs
    pub new_param_name: String,
    pub new_param_expr: String,
    pub new_param_unit: String,
    pub param_edits: BTreeMap<String, String>,
    // Joint tool inputs
    pub joint_name: String,
    pub joint_kind: String,
    pub joint_occ_a: usize,
    pub joint_occ_b: usize,
    pub joint_origin_m: [f64; 3],
    pub joint_axis: [f64; 3],
    // Power-user command console
    pub raw_cmd: String,
    pub raw_json: String,
    /// Generic tool form: JSON parameters of the open tool, and the tool they were prepared for.
    pub tool_json: String,
    pub tool_json_for: String,
    /// Parameter form of the open generic tool (built from the command's input schema).
    pub cmd_form: CmdForm,
    /// All-tools browser filter.
    pub tool_filter: String,
    /// Document revision of each part as last written to the project (by part name).
    pub saved_rev: BTreeMap<String, u64>,
    /// The geometry-asset selection has been read once (the first read binds nothing).
    pub bound_init: bool,
    /// Geometry asset whose part is being edited.
    pub bound_seen: Option<u32>,
    /// Show the move gizmo on the selected body.
    pub gizmo_on: bool,
    // Edit-feature card
    pub edit_feature: Option<u64>,
    pub edit_rename: String,
    pub edit_key: String,
    pub edit_val: String,
    pub edit_info: String,
    /// Schema-driven parameter form for Edit Feature (`timeline.inspect` definition -> `timeline.edit`).
    pub edit_form: CmdForm,
    /// Active tab in the docked right CAD inspector when both a tool and feature edit are open (0 = Tool, 1 = Edit).
    pub inspector_tab: u8,
    /// The timeline menu was drawn once (its opening click must not close it).
    pub menu_seen: bool,
    /// Step and position the timeline menu was opened for (a new target restarts `menu_seen`).
    pub menu_target: Option<(u64, egui::Pos2)>,
    /// The document of each part as last read from or written to the project (by part name).
    pub loaded_json: BTreeMap<String, std::sync::Arc<str>>,
    /// Last `(part_name, doc.geom_rev)` reconciled so idle repaints skip string comparison in O(1).
    reconcile_seen: Option<(String, u64)>,
    /// Parts whose stored document was changed by someone else while this part has unsaved edits.
    pub conflicts: BTreeSet<String>,
    /// Text of the part-name field and the part name it was filled from.
    pub rename_buf: String,
    pub rename_for: String,
    /// The starter part has not been chosen yet (done on the first show, when the project is known).
    pub starter_pending: bool,
    /// Open the material section of the browser once.
    pub focus_material: bool,
    /// "Convert to OMP Model" waits for confirmation.
    pub confirm_convert: bool,
    pub convert_mode: ConvertMode,
    /// Cached sorted/resolved OMP material rows for searchable pickers.
    pub mat_cache_key: u64,
    pub mat_cache: Vec<CachedMaterialRow>,
    /// All-tools tree: `(revision, sketch in progress)` it was built for, then `(tab, panel, id, label, enabled)`.
    pub tools_key: (u64, bool),
    pub tools_cache: Vec<(&'static str, &'static str, &'static str, &'static str, bool)>,
    // prep status
    pub prep_log: String,
    pub defeature_min_area: f64,
    pub defeature_max_fillet_r: f64,
    pub midsurface_max_t: f64,
    pub enclosure_pad: [f64; 3],
    // Floating Part Tree state
    pub browser_collapsed: bool,
    pub browser_width: f32,
    pub fold_doc_settings: bool,
    pub fold_named_views: bool,
    pub fold_origin: bool,
    pub fold_bodies: bool,
    pub fold_sketches: bool,
    pub fold_construction: bool,
    pub fold_joints: bool,
    pub fold_regions: bool,
    pub fold_interfaces: bool,
    pub fold_mesh: bool,
    pub fold_params_mat: bool,
    pub origin_visible: bool,
    /// Visibility of `[XY, YZ, XZ, X, Y, Z, Origin]`.
    pub origin_vis: [bool; 7],
    /// Last `(part_name, host.revision)` already synced to `project.geometries`.
    pub last_synced_asset_rev: Option<(String, u64)>,
    // Named Views (`VIEW / VIEWS`)
    pub saved_views: Vec<SavedNamedView>,
    pub new_view_name: String,
    pub rename_view_idx: Option<usize>,
    pub rename_view_buf: String,
    // OMP Material library filter & validation report
    pub material_filter: String,
    pub material_validation_log: String,
}

impl Default for SolidCraftWorkspace {
    fn default() -> Self {
        // the starter part is chosen on the first show (it must not clash with project assets)
        let host = SolidCraftHost::new("Part1");
        let part_name = "Part1".to_string();
        Self {
            host,
            part_name,
            parked: Vec::new(),
            ribbon: SolidCraftRibbonState::default(),
            nav: NavState::default(),
            cached_rev: 0,
            cached_preview: None,
            cached_bodies: Vec::new(),
            body_faces: Vec::new(),
            bounds: None,
            hidden_bodies: BTreeSet::new(),
            selected_body: 0,
            material_id: "steel_s355".to_string(),
            status_msg: "B-rep CAD kernel ready · Press Shift+K for the command palette".into(),
            status_is_err: false,
            box_dims_m: [0.10, 0.06, 0.04],
            box_center_m: [0.0, 0.0, 0.0],
            cyl_r_m: 0.02,
            cyl_h_m: 0.06,
            cyl_center_m: [0.0, 0.0, 0.0],
            sphere_r_m: 0.03,
            sphere_center_m: [0.0, 0.0, 0.0],
            extrude_dist_m: 0.03,
            revolve_deg: 360.0,
            fillet_r_m: 0.003,
            chamfer_d_m: 0.003,
            shell_t_m: 0.003,
            hole_r_m: 0.008,
            hole_d_m: 0.05,
            bool_op: "new".to_string(),
            move_mm: [10.0, 0.0, 0.0],
            move_copy: false,
            sketch_plane: "xy".to_string(),
            sk_rect: [-40.0, -25.0, 80.0, 50.0],
            sk_circle: [0.0, 0.0, 15.0],
            sk_line: [-30.0, 0.0, 30.0, 0.0],
            new_param_name: "rib_h".to_string(),
            new_param_expr: "15 mm".to_string(),
            new_param_unit: "mm".to_string(),
            param_edits: BTreeMap::new(),
            joint_name: "Revolute1".to_string(),
            joint_kind: "revolute".to_string(),
            joint_occ_a: 0,
            joint_occ_b: 1,
            joint_origin_m: [0.0, 0.0, 0.0],
            joint_axis: [0.0, 0.0, 1.0],
            raw_cmd: "solid.box".to_string(),
            raw_json: r#"{"length": 40, "width": 40, "height": 20, "operation": "new"}"#.to_string(),
            tool_json: "{}".to_string(),
            tool_json_for: String::new(),
            cmd_form: CmdForm::default(),
            tool_filter: String::new(),
            saved_rev: BTreeMap::new(),
            bound_init: false,
            bound_seen: None,
            gizmo_on: true,
            edit_feature: None,
            edit_rename: String::new(),
            edit_key: String::new(),
            edit_val: String::new(),
            edit_info: String::new(),
            edit_form: CmdForm::default(),
            inspector_tab: 0,
            menu_seen: false,
            menu_target: None,
            loaded_json: BTreeMap::new(),
            reconcile_seen: None,
            conflicts: BTreeSet::new(),
            rename_buf: String::new(),
            rename_for: String::new(),
            starter_pending: true,
            focus_material: false,
            confirm_convert: false,
            convert_mode: ConvertMode::Replace,
            mat_cache_key: 0,
            mat_cache: Vec::new(),
            tools_key: (u64::MAX, false),
            tools_cache: Vec::new(),
            prep_log: String::new(),
            defeature_min_area: 1e-5,
            defeature_max_fillet_r: 0.005,
            midsurface_max_t: 0.02,
            enclosure_pad: [0.2, 0.2, 0.2],
            browser_collapsed: false,
            browser_width: 268.0,
            fold_doc_settings: false,
            fold_named_views: false,
            fold_origin: false,
            fold_bodies: true,
            fold_sketches: true,
            fold_construction: false,
            fold_joints: false,
            fold_regions: false,
            fold_interfaces: true,
            fold_mesh: false,
            fold_params_mat: true,
            origin_visible: true,
            origin_vis: [true; 7],
            last_synced_asset_rev: None,
            saved_views: Vec::new(),
            new_view_name: "View 1".to_string(),
            rename_view_idx: None,
            rename_view_buf: String::new(),
            material_filter: String::new(),
            material_validation_log: String::new(),
        }
    }
}

/// Merges the visible bodies into `mesh` (geometry arrays only; mass properties stay as they are)
/// and returns each body's face-id range `[first, end)` (empty for a hidden body).
fn merge_visible(
    bodies: &[BodyTessSi],
    hidden: &BTreeSet<String>,
    mesh: &mut omp::geom::PreviewMesh,
) -> Vec<(u32, u32)> {
    mesh.verts.clear();
    mesh.tris.clear();
    mesh.face_ids.clear();
    mesh.edge_pts.clear();
    mesh.edge_segs.clear();
    mesh.edge_ids.clear();
    mesh.vertices.clear();
    let mut ranges = Vec::with_capacity(bodies.len());
    let mut face_offset = 0u32;
    let mut edge_offset = 0u32;
    for body in bodies {
        if hidden.contains(&body.name) {
            ranges.push((0, 0));
            continue;
        }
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
    ranges
}

/// SolidCraft document stored in the project assembly called `name` (zero-copy borrow).
fn stored_json_ref<'a>(project: &'a Project, name: &str) -> Option<&'a str> {
    project.assemblies.iter().find(|a| a.name == name).and_then(|a| a.solidcraft_json.as_deref())
}

/// SolidCraft document stored in the project assembly called `name`.
fn stored_json(project: &Project, name: &str) -> Option<String> {
    stored_json_ref(project, name).map(str::to_owned)
}

/// Names used by project assemblies and geometry assets.
fn project_names(project: &Project) -> BTreeSet<String> {
    project.assemblies.iter().map(|a| a.name.clone()).chain(project.geometries.iter().map(|g| g.name.clone())).collect()
}

/// `base`, or `base 2`, `base 3`, ... when `taken` has it.
fn unique_name(taken: &BTreeSet<String>, base: &str) -> String {
    if !taken.contains(base) {
        return base.to_string();
    }
    (2..).map(|i| format!("{base} {i}")).find(|n| !taken.contains(n)).unwrap_or_else(|| base.to_string())
}

impl SolidCraftWorkspace {
    pub fn refresh_cache(&mut self) {
        if self.cached_rev != self.host.revision || self.cached_preview.is_none() {
            let (mut preview, bodies) = solidcraft_bridge::host_to_preview_mesh(&mut self.host);
            self.body_faces = merge_visible(&bodies, &self.hidden_bodies, &mut preview);
            self.bounds = geom_nav::verts_bounds(&preview.verts);
            self.cached_preview = Some(preview);
            self.cached_bodies = bodies;
            self.cached_rev = self.host.revision;
            if self.selected_body >= self.cached_bodies.len() {
                self.selected_body = self.cached_bodies.len().saturating_sub(1);
            }
            for p in self.host.parameters() {
                self.param_edits.entry(p.name).or_insert(p.expression);
            }
        }
    }

    /// Forces the preview to be rebuilt (a body was shown or hidden).
    pub fn invalidate_preview(&mut self) {
        self.cached_rev = u64::MAX;
        self.refresh_cache();
    }

    pub fn set_status(&mut self, msg: impl Into<String>, is_err: bool) {
        self.status_msg = msg.into();
        self.status_is_err = is_err;
    }

    fn resolve_density(&self, project: &Project) -> f64 {
        let state = MaterialState::default();
        project
            .material(&self.material_id)
            .map(|m| m.resolve(&state, &[]).rho)
            .filter(|r| r.is_finite() && *r > 0.0)
            .unwrap_or(cad_bridge::DEFAULT_CAD_DENSITY)
    }

    /// Names of all open parts, alphabetical.
    pub fn part_names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.parked.iter().map(|p| p.0.clone()).collect();
        v.push(self.part_name.clone());
        v.sort();
        v.dedup();
        v
    }

    fn reset_after_part_change(&mut self) {
        self.cached_preview = None;
        self.cached_bodies.clear();
        self.body_faces.clear();
        self.bounds = None;
        self.selected_body = 0;
        self.hidden_bodies.clear();
        self.param_edits.clear();
        self.ribbon.active_tool = None;
        self.ribbon.selected_feature = None;
        self.ribbon.timeline_menu = None;
        self.edit_feature = None;
        self.refresh_cache();
    }

    fn make_current(&mut self, name: String, host: SolidCraftHost) {
        let old_host = std::mem::replace(&mut self.host, host);
        let old_name = std::mem::replace(&mut self.part_name, name);
        self.parked.push((old_name, old_host));
        self.starter_pending = false;
        self.reset_after_part_change();
        self.saved_rev.entry(self.part_name.clone()).or_insert(self.host.revision);
    }

    /// Replaces the part being edited by `host` (no parking): the document just read from, or equal to,
    /// the project's (`json`; `None` when the project has no document of that name).
    fn adopt(&mut self, name: String, host: SolidCraftHost, json: Option<String>) {
        self.host = host;
        self.part_name = name.clone();
        match json {
            Some(j) => {
                self.loaded_json.insert(name.clone(), std::sync::Arc::<str>::from(j));
            }
            None => {
                self.loaded_json.remove(&name);
            }
        }
        self.saved_rev.insert(name.clone(), self.host.revision);
        self.conflicts.remove(&name);
        self.reconcile_seen = None;
        self.reset_after_part_change();
    }

    /// Initializes the CAD host cleanly from actual geometric objects in `project` (never creating
    /// a synthetic `ParametricBracket` fallback).
    pub fn init_from_model(&mut self, project: &Project, selected_asset: Option<u32>, selected_asm: usize) {
        if !self.starter_pending {
            return;
        }
        self.starter_pending = false;
        if !self.parked.is_empty() || !self.host.features().is_empty() {
            return;
        }
        // 1. Prefer the selected GeometryAsset (or the first project GeometryAsset).
        if let Some(asset) = selected_asset.and_then(|id| project.geometry(id)).or_else(|| project.geometries.first()) {
            let name = asset.name.clone();
            let id = asset.id;
            if let Some(json) = stored_json(project, &name) {
                match SolidCraftHost::from_design_json(&json) {
                    Ok(host) => {
                        self.adopt(name, host, Some(json));
                        self.bound_init = true;
                        self.bound_seen = Some(id);
                        return;
                    }
                    Err(e) => {
                        let alt = unique_name(&project_names(project), &format!("{name} (new)"));
                        self.adopt(alt.clone(), SolidCraftHost::new(&alt), None);
                        self.set_status(format!("The stored document of '{name}' could not be read: {e}"), true);
                        self.bound_init = true;
                        self.bound_seen = Some(id);
                        return;
                    }
                }
            }
            // Parametric/imported OMP GeometryAsset without a SolidCraft B-rep doc: keep host empty!
            self.adopt(name.clone(), SolidCraftHost::new(&name), None);
            self.bound_init = true;
            self.bound_seen = Some(id);
            return;
        }
        // 2. Otherwise check project.assemblies.
        if !project.assemblies.is_empty() {
            let ai = selected_asm.min(project.assemblies.len() - 1);
            let asm = &project.assemblies[ai];
            let name = asm.name.clone();
            if let Some(json) = asm.solidcraft_json.clone() {
                match SolidCraftHost::from_design_json(&json) {
                    Ok(host) => {
                        self.adopt(name, host, Some(json));
                        return;
                    }
                    Err(e) => {
                        let alt = unique_name(&project_names(project), &format!("{name} (new)"));
                        self.adopt(alt.clone(), SolidCraftHost::new(&alt), None);
                        self.set_status(format!("The stored document of '{name}' could not be read: {e}"), true);
                        return;
                    }
                }
            }
            self.adopt(name.clone(), SolidCraftHost::new(&name), None);
            return;
        }
        // 3. Blank model (or Chrono component-body demo): stay completely empty (no fake bracket).
        let name = unique_name(&project_names(project), "Part1");
        self.adopt(name.clone(), SolidCraftHost::new(&name), None);
    }

    /// Chooses the initial part from actual project geometries/assemblies (empty when model has none).
    pub fn init_starter(&mut self, project: &Project) {
        self.init_from_model(project, project.geometries.first().map(|g| g.id), 0);
    }

    /// Makes the open part `name` the one being edited (its timeline comes with it).
    pub fn switch_part(&mut self, name: &str) -> bool {
        if name == self.part_name {
            return false;
        }
        let Some(i) = self.parked.iter().position(|p| p.0 == name) else { return false };
        let (n, h) = self.parked.remove(i);
        self.make_current(n, h);
        true
    }

    fn unique_part_name(&self, project: &Project, base: &str) -> String {
        let mut taken = project_names(project);
        taken.extend(self.part_names());
        unique_name(&taken, base)
    }

    /// Starts a new empty part with its own timeline.
    pub fn new_part(&mut self, project: &Project) -> String {
        let name = self.unique_part_name(project, "Part");
        self.make_current(name.clone(), SolidCraftHost::new(&name));
        self.loaded_json.remove(&name);
        name
    }

    /// Starts an empty part called exactly `name` (the name of the project asset it belongs to).
    pub fn new_part_named(&mut self, name: &str) {
        self.make_current(name.to_string(), SolidCraftHost::new(name));
        self.loaded_json.remove(name);
    }

    /// Drops the active part (without parking) and resets to an empty untouched host.
    pub(crate) fn clear_to_empty(&mut self, name: &str) {
        self.parked.retain(|(n, _)| n != &self.part_name);
        self.last_synced_asset_rev = None;
        self.adopt(name.to_string(), SolidCraftHost::new(name), None);
    }

    /// Opens the CAD document of a project assembly as a part of its own.
    pub fn open_part_json(&mut self, name: &str, json: &str) -> Result<(), String> {
        if self.part_names().iter().any(|n| n == name) {
            self.switch_part(name);
            return Ok(());
        }
        let host = SolidCraftHost::from_design_json(json)?;
        self.make_current(name.to_string(), host);
        self.saved_rev.insert(name.to_string(), self.host.revision);
        self.loaded_json.insert(name.to_string(), std::sync::Arc::<str>::from(json));
        self.reconcile_seen = None;
        Ok(())
    }

    /// Edits of the part that were not written to the project yet (and could be).
    pub fn has_pending_persist(&self) -> bool {
        if self.starter_pending || self.conflicts.contains(&self.part_name) {
            return false;
        }
        if self.saved_rev.get(&self.part_name) == Some(&self.host.revision) {
            return false;
        }
        // Never treat an empty untouched host as needing persistence.
        !self.host.features().is_empty() || self.loaded_json.contains_key(&self.part_name)
    }

    /// O(1) revision-gated wrapper around [`Self::reconcile`]: skips embedded JSON comparison
    /// whenever `(self.part_name, project_rev)` matches the last reconciled revision.
    pub fn reconcile_rev(&mut self, project: &Project, project_rev: u64) -> bool {
        if self.starter_pending {
            return false;
        }
        if self.reconcile_seen.as_ref().is_some_and(|(n, rev)| *rev == project_rev && n == &self.part_name) {
            return false;
        }
        let reloaded = self.reconcile(project);
        self.reconcile_seen = Some((self.part_name.clone(), project_rev));
        reloaded
    }

    /// Follows the project: when the stored document of the part is no longer the one this part was
    /// loaded from or written as (project undo / redo, another editor), the part is reloaded, or marked
    /// as in conflict when it has edits of its own. Returns true when the part was reloaded.
    pub fn reconcile(&mut self, project: &Project) -> bool {
        if self.starter_pending {
            return false;
        }
        let stored = stored_json_ref(project, &self.part_name);
        if stored == self.loaded_json.get(&self.part_name).map(std::sync::Arc::as_ref) {
            self.conflicts.remove(&self.part_name);
            return false;
        }
        let name = self.part_name.clone();
        if self.saved_rev.get(&name) != Some(&self.host.revision) {
            if stored.is_some() {
                self.conflicts.insert(name);
            }
            return false;
        }
        match stored.map(str::to_owned) {
            Some(json) => match SolidCraftHost::from_design_json(&json) {
                Ok(host) => {
                    self.adopt(name.clone(), host, Some(json));
                    self.set_status(
                        format!("'{name}' changed in the project (undo / redo): its CAD part was reloaded"),
                        false,
                    );
                    true
                }
                Err(e) => {
                    self.conflicts.insert(name.clone());
                    self.set_status(format!("The stored document of '{name}' could not be read: {e}"), true);
                    false
                }
            },
            None => {
                self.loaded_json.remove(&name);
                false
            }
        }
    }

    /// Conflict: drop this part's edits and take the stored document.
    pub fn resolve_reload(&mut self, project: &Project) {
        let name = self.part_name.clone();
        let Some(json) = stored_json(project, &name) else {
            self.conflicts.remove(&name);
            return;
        };
        match SolidCraftHost::from_design_json(&json) {
            Ok(host) => {
                self.adopt(name.clone(), host, Some(json));
                self.set_status(format!("Reloaded '{name}' from the project"), false);
            }
            Err(e) => self.set_status(format!("The stored document of '{name}' could not be read: {e}"), true),
        }
    }

    /// Conflict: keep this part's edits and overwrite the stored document with them.
    pub fn resolve_keep(&mut self, project: &Project) {
        let name = self.part_name.clone();
        match stored_json_ref(project, &name) {
            Some(j) => self.loaded_json.insert(name.clone(), std::sync::Arc::<str>::from(j)),
            None => self.loaded_json.remove(&name),
        };
        self.saved_rev.remove(&name);
        self.conflicts.remove(&name);
        self.reconcile_seen = None;
    }

    /// Conflict: keep this part's edits under a new name, leaving the stored document alone.
    pub fn resolve_save_as(&mut self, project: &Project) -> String {
        let old = self.part_name.clone();
        let new = self.unique_part_name(project, &format!("{old} copy"));
        self.conflicts.remove(&old);
        self.loaded_json.remove(&old);
        self.saved_rev.remove(&old);
        self.part_name = new.clone();
        self.loaded_json.remove(&new);
        self.saved_rev.remove(&new);
        new
    }

    /// Renames the part and, with it, its assembly and the geometry asset it is bound to (nothing new
    /// is created). Returns true when the project changed.
    pub fn rename_part(&mut self, project: &mut Project, new: &str) -> Result<bool, String> {
        let new = new.trim();
        if new.is_empty() {
            return Err("A part needs a name".into());
        }
        let old = self.part_name.clone();
        if new == old {
            return Ok(false);
        }
        if self.part_names().iter().any(|n| n == new) {
            return Err(format!("Another open part is called '{new}'"));
        }
        if project.assemblies.iter().any(|a| a.name == new) {
            return Err(format!("An assembly is already called '{new}'"));
        }
        let bound = self.bound_seen.filter(|id| project.geometry(*id).is_some_and(|g| g.name == old));
        if project.geometries.iter().any(|g| g.name == new && Some(g.id) != bound) {
            return Err(format!("A geometry asset is already called '{new}'"));
        }
        let mut changed = false;
        if let Some(a) = project.assemblies.iter_mut().find(|a| a.name == old) {
            a.name = new.to_string();
            changed = true;
        }
        if let Some(g) = bound.and_then(|id| project.geometry_mut(id)) {
            g.name = new.to_string();
            changed = true;
        }
        if let Some(r) = self.saved_rev.remove(&old) {
            self.saved_rev.insert(new.to_string(), r);
        }
        if let Some(j) = self.loaded_json.remove(&old) {
            self.loaded_json.insert(new.to_string(), j);
        }
        if self.conflicts.remove(&old) {
            self.conflicts.insert(new.to_string());
        }
        self.part_name = new.to_string();
        Ok(changed)
    }

    /// Opens the edit card of a timeline feature.
    pub fn begin_edit(&mut self, id: u64) {
        self.edit_feature = Some(id);
        self.inspector_tab = 1;
        self.ribbon.selected_feature = Some(id);
        self.edit_rename = self.host.features().iter().find(|f| f.id == id).map(|f| f.name.clone()).unwrap_or_default();
        self.refresh_edit_info();
    }

    fn refresh_edit_info(&mut self) {
        let Some(id) = self.edit_feature else { return };
        match self.host.execute("timeline.inspect", json!({ "feature": id })) {
            Ok(v) => {
                if let Some(def) = v.get("definition") {
                    self.edit_form.reset_from_definition(&format!("timeline.edit.{id}"), def);
                } else {
                    self.edit_form.schema = None;
                }
                self.edit_info = serde_json::to_string_pretty(&v).unwrap_or_else(|_| v.to_string());
            }
            Err(e) => {
                self.edit_form.schema = None;
                self.edit_info = e;
            }
        }
    }

    /// Runs a CAD command and reports the outcome in the status line.
    pub(crate) fn run(&mut self, cmd: &str, params: Value, ok_msg: impl Into<String>) -> bool {
        match self.host.execute(cmd, params) {
            Ok(_) => {
                self.refresh_cache();
                self.set_status(ok_msg, false);
                true
            }
            Err(e) => {
                self.set_status(format!("{cmd}: {e}"), true);
                false
            }
        }
    }

    fn apply_view_shortcut(view3d: &mut View3D, bounds: Option<Bounds>, vs: ViewShortcut) {
        let name = match vs {
            ViewShortcut::HomeIso => "iso",
            ViewShortcut::Front => "front",
            ViewShortcut::Back => "back",
            ViewShortcut::Right => "right",
            ViewShortcut::Left => "left",
            ViewShortcut::Top => "top",
            ViewShortcut::Bottom => "bottom",
            ViewShortcut::FitAll => "",
        };
        if !name.is_empty() {
            geom_nav::standard_view(view3d, name);
        }
        if matches!(name, "" | "iso")
            && let Some(b) = bounds
        {
            geom_nav::fit(view3d, b);
        }
    }
}

// =================================================================================================
// Public Geometry Editor Titlebar Helpers
// =================================================================================================

fn draw_part_selector_inner(
    ui: &mut egui::Ui,
    sc: &mut SolidCraftWorkspace,
    project: &mut Project,
    view3d: &mut View3D,
    selected_asset: &mut Option<u32>,
    project_rev: u64,
    out: &mut EditorOut,
    id_salt: &str,
) {
    sc.init_starter(project);

    let part_names = sc.part_names();
    let cur_part = sc.part_name.clone();
    let open_names: BTreeSet<String> = part_names.iter().cloned().collect();
    let mut openable: Vec<String> = project
        .geometries
        .iter()
        .map(|g| g.name.clone())
        .chain(project.assemblies.iter().filter(|a| a.solidcraft_json.is_some()).map(|a| a.name.clone()))
        .filter(|n| !open_names.contains(n))
        .collect();
    openable.sort();
    openable.dedup();

    let mut switch_part: Option<String> = None;
    let mut open_asset: Option<String> = None;
    let mut new_part = false;

    egui::ComboBox::from_id_salt(id_salt)
        .width(120.0)
        .selected_text(RichText::new(&cur_part).small())
        .show_ui(ui, |ui| {
            for n in &part_names {
                if ui.selectable_label(*n == cur_part, n).clicked() {
                    switch_part = Some(n.clone());
                }
            }
            ui.separator();
            if ui.button("+ New part").clicked() {
                new_part = true;
            }
            if !openable.is_empty() {
                ui.separator();
                ui.label(RichText::new("Open project asset").small().weak());
                egui::ScrollArea::vertical().max_height(180.0).id_salt((id_salt, "open_scroll")).show(ui, |ui| {
                    for n in &openable {
                        if ui.button(n).clicked() {
                            open_asset = Some(n.clone());
                        }
                    }
                });
            }
        })
        .response
        .on_hover_text("Part being edited; each part has its own timeline");

    if (new_part || switch_part.is_some() || open_asset.is_some()) && persist_part(sc, project) {
        out.changed = true;
        out.discrete_commit = true;
    }
    if let Some(n) = open_asset {
        let opened = open_asset_part(sc, project, &n);
        if let Some(gid) = project.geometries.iter().find(|g| g.name == n).map(|g| g.id) {
            *selected_asset = Some(gid);
            sc.bound_seen = Some(gid);
        }
        view3d.fitted = false;
        match opened {
            Ok(()) => sc.set_status(format!("Editing the CAD part of '{n}'"), false),
            Err(e) => sc.set_status(e, true),
        }
    }
    if new_part {
        let n = sc.new_part(project);
        view3d.fitted = false;
        sc.set_status(format!("New part '{n}' with an empty timeline"), false);
    }
    if let Some(n) = switch_part {
        if sc.switch_part(&n) {
            view3d.fitted = false;
            sc.set_status(format!("Editing part '{n}'"), false);
        }
    }
    if sc.reconcile_rev(project, project_rev) {
        view3d.fitted = false;
    }
}

/// Render the CAD part selector ComboBox in the Geometry Editor window's custom titlebar.
/// Calls `init_starter` if needed, persists the current part before switching, and fits the view.
pub fn draw_part_selector(ui: &mut egui::Ui, d: &mut Doc, out: &mut EditorOut) {
    let Doc { project, geom_editor, geom_rev, .. } = d;
    draw_part_selector_inner(
        ui,
        &mut geom_editor.solidcraft,
        project,
        &mut geom_editor.view3d,
        &mut geom_editor.selected_asset,
        *geom_rev,
        out,
        "sc_part_combo",
    );
}

/// Whether the active CAD document has an undo step available.
pub fn can_cad_undo(d: &Doc) -> bool {
    d.geom_editor.solidcraft.host.can_undo()
}

/// Whether the active CAD document has a redo step available.
pub fn can_cad_redo(d: &Doc) -> bool {
    d.geom_editor.solidcraft.host.can_redo()
}

/// Trigger Undo on the active CAD document. Returns `true` if undo succeeded.
pub fn trigger_cad_undo(d: &mut Doc) -> bool {
    let sc = &mut d.geom_editor.solidcraft;
    match sc.host.undo() {
        Ok(_) => {
            sc.refresh_cache();
            sc.set_status("Undo", false);
            true
        }
        Err(e) => {
            sc.set_status(e, true);
            false
        }
    }
}

/// Trigger Redo on the active CAD document. Returns `true` if redo succeeded.
pub fn trigger_cad_redo(d: &mut Doc) -> bool {
    let sc = &mut d.geom_editor.solidcraft;
    match sc.host.redo() {
        Ok(_) => {
            sc.refresh_cache();
            sc.set_status("Redo", false);
            true
        }
        Err(e) => {
            sc.set_status(e, true);
            false
        }
    }
}

/// Toggle the searchable CAD Command Palette (`Shift+K`).
pub fn toggle_command_palette(d: &mut Doc) {
    let r = &mut d.geom_editor.solidcraft.ribbon;
    r.palette_open = !r.palette_open;
}

/// Open the confirmation dialog to convert the CAD assembly to an OMP multiphysics model.
pub fn trigger_convert_to_omp(d: &mut Doc) {
    d.geom_editor.solidcraft.confirm_convert = true;
}

/// Enters or finishes 2D sketch mode in the active CAD host when the workflow ribbon toggles `GeomSubView::Sketch`.
pub fn ensure_sketch_mode(d: &mut Doc, enter: bool, out: &mut EditorOut) {
    let Doc { project, geom_editor, .. } = d;
    let sc = &mut geom_editor.solidcraft;
    let view3d = &mut geom_editor.view3d;
    sc.init_from_model(project, geom_editor.selected_asset, geom_editor.cad.selected_asm);
    sc.refresh_cache();
    let mut jump = None;
    if enter && sc.host.active_sketch().is_none() {
        dispatch_action(SolidCraftAction::Command("sketch.create".into()), sc, project, view3d, out, &mut jump);
    } else if !enter && sc.host.active_sketch().is_some() {
        dispatch_action(SolidCraftAction::Command("sketch.finish".into()), sc, project, view3d, out, &mut jump);
    }
    sc.ribbon.active_tab = if sc.host.active_sketch().is_some() { "SKETCH".into() } else { "MODEL".into() };
    sc.refresh_cache();
}

/// Dispatches an app workflow ribbon `omp_cad_cmd` string into the embedded SolidCraft CAD editor.
pub fn dispatch_ribbon_cad_cmd(cmd: &str, d: &mut Doc, out: &mut EditorOut) -> Option<GeomEditorStage> {
    let Doc { project, geom_editor, .. } = d;
    let sc = &mut geom_editor.solidcraft;
    let view3d = &mut geom_editor.view3d;
    sc.init_from_model(project, geom_editor.selected_asset, geom_editor.cad.selected_asm);
    sc.refresh_cache();

    let mut jump_to_stage: Option<GeomEditorStage> = None;

    if cmd == "file.import" {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter("CAD / Mesh / Assembly", &["step", "stp", "stl", "obj", "3mf", "urdf", "xml"])
            .pick_file()
        {
            let pstr = path.to_string_lossy().to_string();
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
            match ext.as_str() {
                "step" | "stp" => match sc.host.import_step(&pstr) {
                    Ok(_) => {
                        sc.refresh_cache();
                        view3d.fitted = false;
                        sc.set_status(format!("Imported STEP: {}", path.display()), false);
                    }
                    Err(e) => sc.set_status(format!("STEP import failed: {e}"), true),
                },
                "stl" | "obj" | "3mf" => {
                    if sc.run("file.insert_mesh", json!({ "path": pstr }), format!("Inserted mesh: {}", path.display())) {
                        view3d.fitted = false;
                    }
                }
                "urdf" | "xml" => match std::fs::read_to_string(&path)
                    .map_err(|e| e.to_string())
                    .and_then(|txt| omp_cad::import_urdf(&txt))
                {
                    Ok(asm) => {
                        let name = asm.name.clone();
                        project.assemblies.push(asm);
                        geom_editor.cad.selected_asm = project.assemblies.len() - 1;
                        geom_editor.cad.clear_asm_cache();
                        view3d.fitted = false;
                        out.changed = true;
                        out.discrete_commit = true;
                        sc.set_status(format!("Imported URDF assembly '{name}'"), false);
                        jump_to_stage = Some(GeomEditorStage::AssemblyMaterials);
                    }
                    Err(e) => sc.set_status(format!("URDF import failed: {e}"), true),
                },
                _ => sc.set_status(format!("Unsupported CAD import extension '.{ext}'"), true),
            }
        }
        return jump_to_stage;
    }

    let mapped = match cmd {
        "sketch.arc" => "sketch.arc.three_point",
        "sketch.spline" => "sketch.spline.fit_point",
        "sketch.constrain.hv" => "sketch.constraint.horizontal_vertical",
        "sketch.constrain.coincident" => "sketch.constraint.coincident",
        "sketch.constrain.equal" => "sketch.constraint.equal",
        "sketch.constrain.tangent" => "sketch.constraint.tangent",
        "sketch.constrain.fix" => "sketch.constraint.fix",
        "solid.pattern" => "solid.pattern.rectangular",
        "prep.defeature" => "omp.prep_defeature",
        "prep.midsurface" => "omp.prep_midsurface",
        "prep.enclosure" => "omp.prep_fluid",
        "manage.parameters" => "parameters.change",
        other => other,
    };

    dispatch_action(SolidCraftAction::Command(mapped.to_string()), sc, project, view3d, out, &mut jump_to_stage);
    sc.ribbon.active_tab = if sc.host.active_sketch().is_some() { "SKETCH".into() } else { "MODEL".into() };
    sc.refresh_cache();
    jump_to_stage
}

/// Whether the named asset currently has a SolidCraft B-rep document (stored or live).
pub(crate) fn asset_has_solidcraft(sc: &SolidCraftWorkspace, project: &Project, asset_name: &str) -> bool {
    stored_json_ref(project, asset_name).is_some()
        || (sc.part_name == asset_name && (!sc.host.features().is_empty() || sc.host.active_sketch().is_some()))
}

/// Switches the active SolidCraft host to follow `asset_name` (loading its stored JSON if present,
/// or adopting an empty host without fabricating starter bodies or parking empty hosts).
pub(crate) fn switch_to_asset_part(
    sc: &mut SolidCraftWorkspace,
    project: &mut Project,
    asset_name: &str,
    asset_id: Option<u32>,
    out: &mut EditorOut,
) {
    if persist_part(sc, project) {
        out.changed = true;
        out.discrete_commit = true;
    }
    if sc.part_name == asset_name {
        sc.bound_init = true;
        sc.bound_seen = asset_id;
        return;
    }
    // Park previous part only if it actually has content or stored JSON.
    let had_content = !sc.host.features().is_empty() || sc.loaded_json.contains_key(&sc.part_name);
    if had_content {
        let old_host = std::mem::replace(&mut sc.host, SolidCraftHost::new(asset_name));
        let old_name = std::mem::replace(&mut sc.part_name, asset_name.to_string());
        if let Some(pos) = sc.parked.iter().position(|(n, _)| n == &old_name) {
            sc.parked[pos].1 = old_host;
        } else {
            sc.parked.push((old_name, old_host));
        }
    }
    if let Some(pos) = sc.parked.iter().position(|(n, _)| n == asset_name) {
        let (n, h) = sc.parked.remove(pos);
        let loaded = sc.loaded_json.get(&n).map(|s| s.to_string());
        sc.adopt(n, h, loaded);
    } else if let Some(json) = stored_json(project, asset_name) {
        match SolidCraftHost::from_design_json(&json) {
            Ok(host) => sc.adopt(asset_name.to_string(), host, Some(json)),
            Err(e) => {
                let alt = sc.unique_part_name(project, &format!("{asset_name} (new)"));
                sc.adopt(alt.clone(), SolidCraftHost::new(&alt), None);
                sc.set_status(format!("Stored CAD document of '{asset_name}' could not be read: {e}"), true);
            }
        }
    } else {
        sc.adopt(asset_name.to_string(), SolidCraftHost::new(asset_name), None);
    }
    sc.bound_init = true;
    sc.bound_seen = asset_id;
}

/// Creates a new empty 3D `GeometryAsset` + matching empty SolidCraft part, selects it, and returns `(id, name)`.
pub(crate) fn create_new_3d_cad_part(
    sc: &mut SolidCraftWorkspace,
    project: &mut Project,
    selected_asset: &mut Option<u32>,
    out: &mut EditorOut,
) -> (u32, String) {
    if persist_part(sc, project) {
        out.changed = true;
        out.discrete_commit = true;
    }
    let name = sc.unique_part_name(project, "Part");
    let asset = GeometryAsset {
        id: 1,
        name: name.clone(),
        dim: GeomDim::D3,
        mesh_spec: Some(default_mesh_spec(GeomDim::D3)),
        ..GeometryAsset::default()
    };
    let id = project.add_geometry(asset);
    *selected_asset = Some(id);
    switch_to_asset_part(sc, project, &name, Some(id), out);
    out.changed = true;
    out.discrete_commit = true;
    (id, name)
}

/// Automatically links/updates a project 3D `GeometryAsset` whenever SolidCraft B-rep bodies exist,
/// so SolidCraft parts immediately appear in the Geometry switcher and can be meshed / bound to
/// components without a manual push step.
pub(crate) fn sync_solidcraft_to_asset(
    sc: &mut SolidCraftWorkspace,
    project: &mut Project,
    selected_asset: &mut Option<u32>,
) -> bool {
    if sc.cached_bodies.is_empty() {
        return false;
    }
    if sc.last_synced_asset_rev.as_ref().is_some_and(|(n, r)| n == &sc.part_name && *r == sc.host.revision) {
        return false;
    }
    let mut feats: Vec<GeomFeature> = Vec::with_capacity(sc.cached_bodies.len());
    let mut next_fid = 1u32;
    for b in &sc.cached_bodies {
        let one = solidcraft_bridge::body_to_geometry_asset(b, Some(&sc.material_id));
        for mut f in one.features {
            f.id = next_fid;
            next_fid += 1;
            feats.push(f);
        }
    }
    if feats.is_empty() {
        return false;
    }
    if let Some(g) = project.geometries.iter_mut().find(|g| g.name == sc.part_name) {
        g.dim = GeomDim::D3;
        g.features = feats;
        g.next_feature_id = next_fid;
        if g.mesh_spec.is_none() {
            g.mesh_spec = Some(default_mesh_spec(GeomDim::D3));
        }
        *selected_asset = Some(g.id);
        sc.bound_seen = Some(g.id);
    } else {
        let asset = GeometryAsset {
            id: 1,
            name: sc.part_name.clone(),
            dim: GeomDim::D3,
            features: feats,
            next_feature_id: next_fid,
            mesh_spec: Some(default_mesh_spec(GeomDim::D3)),
            ..GeometryAsset::default()
        };
        let id = project.add_geometry(asset);
        *selected_asset = Some(id);
        sc.bound_seen = Some(id);
    }
    sc.last_synced_asset_rev = Some((sc.part_name.clone(), sc.host.revision));
    true
}

/// Processes CAD keyboard shortcuts (when in CAD stage on 3D/SolidCraft) and the global `Shift+K` command palette.
pub(crate) fn process_cad_shortcuts_and_palette(
    ctx: &egui::Context,
    d: &mut Doc,
    out: &mut EditorOut,
    allow_cad_shortcuts: bool,
    jump_to_stage: &mut Option<GeomEditorStage>,
) {
    let Doc { project, geom_editor, .. } = d;
    let sc = &mut geom_editor.solidcraft;
    let view3d = &mut geom_editor.view3d;
    let mut pending_actions = if allow_cad_shortcuts {
        handle_shortcuts(ctx, &sc.host, &mut sc.ribbon)
    } else {
        Vec::new()
    };
    if let Some(cmd) = draw_command_palette(ctx, &sc.host, &mut sc.ribbon) {
        pending_actions.push(SolidCraftAction::Command(cmd));
    }
    for act in pending_actions {
        dispatch_action(act, sc, project, view3d, out, jump_to_stage);
    }
    sc.refresh_cache();
    if sync_solidcraft_to_asset(sc, project, &mut geom_editor.selected_asset) {
        geom_editor.view_target = GeomViewTarget::Asset;
        out.changed = true;
    }
}

/// Draws the SolidCraft top ribbon inside the detached Geometry Editor window (`!embedded`).
pub(crate) fn draw_detached_cad_ribbon(
    ui: &mut egui::Ui,
    d: &mut Doc,
    out: &mut EditorOut,
    jump_to_stage: &mut Option<GeomEditorStage>,
) {
    let Doc { project, geom_editor, .. } = d;
    let sc = &mut geom_editor.solidcraft;
    let view3d = &mut geom_editor.view3d;
    let mut rib_acts = Vec::new();
    egui::Panel::top("omp_solidcraft_ribbon").frame(egui::Frame::NONE).show(ui, |ui| {
        rib_acts = draw_top_ribbon(ui, &sc.host, &mut sc.ribbon);
    });
    for act in rib_acts {
        dispatch_action(act, sc, project, view3d, out, jump_to_stage);
    }
    sc.refresh_cache();
    if sync_solidcraft_to_asset(sc, project, &mut geom_editor.selected_asset) {
        geom_editor.view_target = GeomViewTarget::Asset;
        out.changed = true;
    }
}

/// Draws the bottom feature history timeline bar (without the redundant part selector, since the
/// Geometry switcher now lives prominently at the top of the floating Model Tree).
pub(crate) fn draw_bottom_timeline_bar(
    ui: &mut egui::Ui,
    d: &mut Doc,
    out: &mut EditorOut,
    embedded: bool,
    jump_to_stage: &mut Option<GeomEditorStage>,
) {
    let dark = ui.visuals().dark_mode;
    let Doc { project, geom_editor, .. } = d;
    let sc = &mut geom_editor.solidcraft;
    let view3d = &mut geom_editor.view3d;

    sc.ribbon.active_tab = if sc.host.active_sketch().is_some() {
        "SKETCH".to_string()
    } else if embedded || sc.ribbon.active_tab == "SKETCH" {
        "MODEL".to_string()
    } else {
        sc.ribbon.active_tab.clone()
    };

    let tl_id = if embedded { "omp_solidcraft_timeline_emb" } else { "omp_solidcraft_timeline" };
    let tl_h = if embedded { 34.0 } else { 36.0 };
    egui::Panel::bottom(tl_id)
        .exact_size(tl_h)
        .show_separator_line(false)
        .frame(egui::Frame::new().fill(theme::panel_alt_fill(dark)).inner_margin(egui::Margin::symmetric(6, 2)))
        .show(ui, |ui| {
            let bar = ui.max_rect();
            ui.painter().hline(bar.x_range(), bar.top() + 0.5, Stroke::new(1.0, theme::border_subtle(dark)));
            let free_left = if embedded {
                ui.ctx()
                    .data(|m| m.get_temp::<egui::Rect>(egui::Id::unique("omp_free_canvas_rect")))
                    .map(|fr| (fr.left() - bar.left()).max(6.0))
                    .unwrap_or(6.0)
            } else {
                0.0
            };
            ui.horizontal(|ui| {
                if free_left > 0.0 {
                    ui.add_space(free_left);
                }
                ui.spacing_mut().item_spacing.x = 4.0;
                if icons::tool_button(ui, ic::SEARCH, 14.0, "Open CAD command palette (Shift+K)").clicked() {
                    sc.ribbon.palette_open = !sc.ribbon.palette_open;
                }
                ui.separator();
                let tl_acts = draw_timeline_bar(ui, &sc.host, &mut sc.ribbon);
                for act in tl_acts {
                    dispatch_action(act, sc, project, view3d, out, jump_to_stage);
                }
            });
        });
    show_timeline_menu(ui.ctx(), sc);
    sc.refresh_cache();
    if sync_solidcraft_to_asset(sc, project, &mut geom_editor.selected_asset) {
        geom_editor.view_target = GeomViewTarget::Asset;
        out.changed = true;
    }
}

/// Renders the SolidCraft Tool or Edit-Feature body inside the unified right-docked CAD inspector.
pub(crate) fn draw_cad_inspector_body(ui: &mut egui::Ui, d: &mut Doc, out: &mut EditorOut, dark: bool) {
    let Doc { project, geom_editor, .. } = d;
    let sc = &mut geom_editor.solidcraft;
    let view3d = &mut geom_editor.view3d;
    if sc.inspector_tab == 0
        && let Some(tool_id) = sc.ribbon.active_tool.clone()
    {
        draw_active_tool_form(ui, &tool_id, sc, project, view3d, out, dark);
    } else if let Some(id) = sc.edit_feature {
        if let Some(f) = sc.host.features().into_iter().find(|f| f.id == id) {
            draw_edit_feature_contents(ui, sc, &f, dark);
        } else {
            sc.edit_feature = None;
        }
    }
    sc.refresh_cache();
    if sync_solidcraft_to_asset(sc, project, &mut geom_editor.selected_asset) {
        geom_editor.view_target = GeomViewTarget::Asset;
        out.changed = true;
    }
}

/// Dispatches a CAD action triggered from the unified floating Model Tree.
pub(crate) fn run_tree_cad_command(
    cmd: String,
    d: &mut Doc,
    out: &mut EditorOut,
    jump_to_stage: &mut Option<GeomEditorStage>,
) {
    let Doc { project, geom_editor, .. } = d;
    let sc = &mut geom_editor.solidcraft;
    let view3d = &mut geom_editor.view3d;
    dispatch_action(SolidCraftAction::Command(cmd), sc, project, view3d, out, jump_to_stage);
    sc.refresh_cache();
    if sync_solidcraft_to_asset(sc, project, &mut geom_editor.selected_asset) {
        geom_editor.view_target = GeomViewTarget::Asset;
        out.changed = true;
    }
}

/// Public wrapper to show the Stage 1 Convert-to-OMP modal on `Doc`.
pub(crate) fn show_convert_dialog_for_doc(ctx: &egui::Context, d: &mut Doc, out: &mut EditorOut) {
    let Doc { project, geom_editor, .. } = d;
    show_convert_dialog(ctx, &mut geom_editor.solidcraft, project, &mut geom_editor.selected_asset, out);
}

/// Public wrapper for emitting 3D origin plane/axis guides into the unified 3D viewport.
pub(crate) fn append_origin_guides_pub(
    sc: &SolidCraftWorkspace,
    bounds: Option<Bounds>,
    dark: bool,
    lines3d: &mut Vec<([f64; 3], [f64; 3], Color32)>,
    points: &mut Vec<([f64; 3], Color32, f32)>,
) {
    append_origin_guides(sc, bounds, dark, lines3d, points);
}

/// Draws bottom-left status and bottom-right shortcut scrim pills inside the unified 3D viewport.
pub(crate) fn draw_viewport_status_pills(
    ui: &egui::Ui,
    rect: egui::Rect,
    free_left: Option<f32>,
    status_text: &str,
    status_is_err: bool,
    last_shortcut: Option<&str>,
    perf_rect: Option<egui::Rect>,
    dark: bool,
) {
    let col = if status_is_err { theme::error(dark) } else { theme::success(dark) };
    let scrim = theme::scrim_fill(dark);
    let scrim_stroke = Stroke::new(1.0, theme::popover_stroke(dark));
    let p = ui.painter().with_clip_rect(rect);
    let pad = vec2(7.0, 3.0);

    let status_left = free_left.unwrap_or(rect.left()).max(rect.left()) + 8.0;
    let mut right_edge_for_status = rect.right() - 10.0;
    if rect.width() >= 420.0 {
        let hint = match last_shortcut {
            Some(last) => format!("Key: {last}"),
            None if rect.width() < 780.0 => "S sketch · E extrude · Shift+K".to_string(),
            None => "drag orbit · shift+drag pan · wheel zoom · S sketch · E extrude · Shift+K".to_string(),
        };
        let hint_col = ui.visuals().weak_text_color();
        let hg = p.layout_no_wrap(hint, egui::FontId::proportional(theme::FONT_MIN), hint_col);
        let hsz = hg.size() + pad * 2.0;
        let mut h_rect = egui::Rect::from_min_size(pos2(rect.right() - 8.0 - hsz.x, rect.bottom() - 8.0 - hsz.y), hsz);
        if let Some(pr) = perf_rect
            && pr.intersects(h_rect)
        {
            h_rect = h_rect.translate(vec2(0.0, pr.top() - 6.0 - h_rect.bottom()));
        }
        p.rect_filled(h_rect, CornerRadius::same(theme::r_sm()), scrim);
        p.rect_stroke(h_rect, CornerRadius::same(theme::r_sm()), scrim_stroke, StrokeKind::Inside);
        p.galley(h_rect.min + pad, hg, hint_col);
        right_edge_for_status = h_rect.left() - 8.0;
    }
    if !status_text.is_empty() && right_edge_for_status > status_left + 96.0 {
        let max_sw = (right_edge_for_status - status_left - pad.x * 2.0).max(80.0);
        let sg = p.layout(status_text.to_string(), egui::FontId::proportional(theme::FONT_MIN), col, max_sw);
        let ssz = sg.size() + pad * 2.0;
        let s_rect = egui::Rect::from_min_size(pos2(status_left, rect.bottom() - 8.0 - ssz.y), ssz);
        p.rect_filled(s_rect, CornerRadius::same(theme::r_sm()), scrim);
        p.rect_stroke(s_rect, CornerRadius::same(theme::r_sm()), scrim_stroke, StrokeKind::Inside);
        p.galley(s_rect.min + pad, sg, col);
    }
}

/// Render the embedded CAD editor inside OMP's Geometry Editor window (detached mode with internal ribbon).
#[allow(dead_code)]
pub fn show_solidcraft_cad_ui(ui: &mut egui::Ui, d: &mut Doc, out: &mut EditorOut) {
    show_solidcraft_cad_ui_mode(ui, d, out, false);
}

/// Legacy entrypoint kept compiling cleanly; unified Geometry workspace now orchestrates all
/// stages directly via `geom_editor::show_embedded` / `editor_contents_impl`.
#[allow(dead_code)]
pub fn show_solidcraft_cad_ui_mode(ui: &mut egui::Ui, d: &mut Doc, out: &mut EditorOut, embedded: bool) {
    let dark = ui.visuals().dark_mode;
    let mut jump_to_stage = None;
    process_cad_shortcuts_and_palette(ui.ctx(), d, out, true, &mut jump_to_stage);
    if !embedded {
        draw_detached_cad_ribbon(ui, d, out, &mut jump_to_stage);
    }
    draw_bottom_timeline_bar(ui, d, out, embedded, &mut jump_to_stage);
    let rect = ui.available_rect_before_wrap();
    egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| {
        viewkit::empty_state(
            ui,
            ic::CUBE,
            "No geometry in this model yet",
            "Start a sketch (S), add a primitive from Create, or import CAD/mesh.",
        );
    });
    let mut pending_cmds = Vec::new();
    draw_unified_floating_tree(ui.ctx(), rect, None, embedded, d, out, &mut jump_to_stage, &mut pending_cmds, dark);
    for cmd in pending_cmds {
        run_tree_cad_command(cmd, d, out, &mut jump_to_stage);
    }
    show_convert_dialog_for_doc(ui.ctx(), d, out);
    if let Some(st) = jump_to_stage {
        d.geom_editor.stage = st;
    }
}

/// Emits 3D wireframe construction planes (`XY`, `YZ`, `XZ`), coordinate axes (`X`, `Y`, `Z`),
/// and origin point according to `sc.origin_vis[0..7]` so the Origin tree eye icons work live.
fn append_origin_guides(
    sc: &SolidCraftWorkspace,
    bounds: Option<Bounds>,
    dark: bool,
    lines3d: &mut Vec<([f64; 3], [f64; 3], Color32)>,
    points: &mut Vec<([f64; 3], Color32, f32)>,
) {
    let diag = bounds
        .map(|(lo, hi)| {
            let d = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]];
            (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
        })
        .filter(|d| d.is_finite() && *d > 1e-4)
        .unwrap_or(0.2);
    let hs = (diag * 0.42).clamp(0.03, 5.0);
    let ax_len = hs * 1.15;

    let mut add_plane = |u: [f64; 3], v: [f64; 3], active: bool, col: Color32| {
        let c = if active { col } else { col.gamma_multiply(0.42) };
        let pt = |a: f64, b: f64| [u[0] * a + v[0] * b, u[1] * a + v[1] * b, u[2] * a + v[2] * b];
        let p00 = pt(-hs, -hs);
        let p10 = pt(hs, -hs);
        let p11 = pt(hs, hs);
        let p01 = pt(-hs, hs);
        lines3d.push((p00, p10, c));
        lines3d.push((p10, p11, c));
        lines3d.push((p11, p01, c));
        lines3d.push((p01, p00, c));
        let sub_c = c.gamma_multiply(0.5);
        lines3d.push((pt(-hs, 0.0), pt(hs, 0.0), sub_c));
        lines3d.push((pt(0.0, -hs), pt(0.0, hs), sub_c));
    };

    // 0: XY, 1: YZ, 2: XZ
    if sc.origin_vis[0] {
        add_plane([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], sc.sketch_plane == "xy", theme::vp_axis(2, dark));
    }
    if sc.origin_vis[1] {
        add_plane([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], sc.sketch_plane == "yz", theme::vp_axis(0, dark));
    }
    if sc.origin_vis[2] {
        add_plane([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], sc.sketch_plane == "xz", theme::vp_axis(1, dark));
    }
    // 3: X, 4: Y, 5: Z
    if sc.origin_vis[3] {
        lines3d.push(([0.0, 0.0, 0.0], [ax_len, 0.0, 0.0], theme::vp_axis(0, dark)));
    }
    if sc.origin_vis[4] {
        lines3d.push(([0.0, 0.0, 0.0], [0.0, ax_len, 0.0], theme::vp_axis(1, dark)));
    }
    if sc.origin_vis[5] {
        lines3d.push(([0.0, 0.0, 0.0], [0.0, 0.0, ax_len], theme::vp_axis(2, dark)));
    }
    // 6: Origin point
    if sc.origin_vis[6] {
        points.push(([0.0, 0.0, 0.0], theme::accent(dark), 4.5));
    }
}

/// Frosted floating card frame using OMP theme surface, border, radius, and shadow tokens.
fn floating_card_frame(dark: bool) -> egui::Frame {
    egui::Frame::NONE
        .corner_radius(theme::r_md())
        .fill(theme::popover_fill(dark))
        .stroke(Stroke::new(1.0, theme::border_default(dark)))
        .shadow(theme::shadow_card(dark))
        .inner_margin(egui::Margin::same(8))
}

/// Unified Floating Model Tree rendered over the top-left of the viewport across all three
/// Geometry stages (`CAD`, `Assembly`, `Mesh and interfaces`) and for 3D, 2D, 1D, Assembly, and
/// Model Preview targets.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw_unified_floating_tree(
    ctx: &egui::Context,
    viewport_rect: egui::Rect,
    free_left: Option<f32>,
    embedded: bool,
    d: &mut Doc,
    out: &mut EditorOut,
    jump_to_stage: &mut Option<GeomEditorStage>,
    pending_cmds: &mut Vec<String>,
    dark: bool,
) {
    let t = ScTokens::get();
    let has_floating_proj_tree = embedded && free_left.is_some_and(|fl| fl > viewport_rect.left() + 20.0);
    let anchor_x = free_left.unwrap_or(viewport_rect.left()).max(viewport_rect.left()) + theme::FLOAT_MARGIN;
    let top_offset = if embedded {
        if has_floating_proj_tree { theme::FLOAT_MARGIN } else { 46.0 }
    } else {
        42.0
    };
    let avail_w = (viewport_rect.right() - anchor_x - 132.0).max(196.0);
    let card_w = d.geom_editor.solidcraft.browser_width.clamp(196.0, (viewport_rect.width() * 0.42).max(196.0).min(avail_w));
    let max_h = (viewport_rect.height() - top_offset - 58.0).max(120.0);
    let anchor_pos = pos2(anchor_x, viewport_rect.top() + top_offset);

    // Precompute snapshot lists for the Geometry Switcher dropdown
    let mut geom_list: Vec<(u32, String, GeomDim, usize)> = d
        .project
        .geometries
        .iter()
        .map(|g| {
            let n_uses = asset_consumers(&d.project, g.id).len();
            (g.id, g.name.clone(), g.dim, n_uses)
        })
        .collect();
    geom_list.sort_by(|a, b| a.1.to_lowercase().cmp(&b.1.to_lowercase()).then_with(|| a.0.cmp(&b.0)));

    let geom_names: BTreeSet<String> = d.project.geometries.iter().map(|g| g.name.clone()).collect();
    let standalone_asms: Vec<(usize, String, usize)> = d
        .project
        .assemblies
        .iter()
        .enumerate()
        .filter(|(_, a)| !geom_names.contains(&a.name))
        .map(|(i, a)| (i, a.name.clone(), a.instances.len().max(a.parts.len())))
        .collect();

    let preview_body_count = d
        .preview
        .as_ref()
        .map(|p| p.visuals.len() + usize::from(!p.cfd.edges.is_empty()))
        .unwrap_or(0);
    let has_model_preview = preview_body_count > 0 || !d.project.components.is_empty();

    let view_target = d.geom_editor.view_target;
    let sel_asset_id = d.geom_editor.selected_asset;
    let sel_asset_meta: Option<(u32, String, GeomDim)> =
        sel_asset_id.and_then(|id| d.project.geometry(id).map(|g| (g.id, g.name.clone(), g.dim)));

    let switcher_label = match view_target {
        GeomViewTarget::ModelPreview => {
            if preview_body_count > 0 {
                format!("Model bodies ({preview_body_count})")
            } else {
                "All model geometry".to_string()
            }
        }
        GeomViewTarget::Assembly => d
            .project
            .assemblies
            .get(d.geom_editor.cad.selected_asm)
            .map(|a| format!("[ASM] {}", a.name))
            .unwrap_or_else(|| "Assembly".to_string()),
        GeomViewTarget::Asset => {
            if let Some((_, ref name, dim)) = sel_asset_meta {
                let (tag, _) = theme::dim_badge(dim, dark);
                format!("[{tag}] {name}")
            } else if !d.geom_editor.solidcraft.host.features().is_empty() {
                format!("[3D] {}", d.geom_editor.solidcraft.part_name)
            } else if preview_body_count > 0 {
                format!("Model bodies ({preview_body_count})")
            } else {
                "No geometry".to_string()
            }
        }
    };

    let mut pick_asset: Option<u32> = None;
    let mut pick_asm: Option<usize> = None;
    let mut pick_model_preview = false;
    let mut dup_asset: Option<u32> = None;
    let mut req_delete_asset: Option<u32> = None;
    let mut quick_cmd: Option<&'static str> = None;
    let mut toggle_model_preview_overlay = false;

    let area_id = if embedded { "omp_solidcraft_floating_browser_emb" } else { "omp_solidcraft_floating_browser" };
    egui::Area::new(egui::Id::unique(area_id))
        .order(egui::Order::Middle)
        .fixed_pos(anchor_pos)
        .show(ctx, |ui| {
            floating_card_frame(dark).show(ui, |ui| {
                ui.set_width(card_w);

                // ---- Top Header: Collapse chevron + prominent Geometry Switcher Dropdown ----
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    let collapsed = d.geom_editor.solidcraft.browser_collapsed;
                    let chev = if collapsed { "▸" } else { "▾" };
                    if ui
                        .add(egui::Button::new(RichText::new(chev).strong()).frame(false))
                        .on_hover_text(if collapsed { "Expand model tree" } else { "Collapse model tree" })
                        .clicked()
                    {
                        d.geom_editor.solidcraft.browser_collapsed = !collapsed;
                    }
                    let combo_w = (card_w - 26.0).max(130.0);
                    egui::ComboBox::from_id_salt(if embedded {
                        "omp_geom_switcher_emb"
                    } else {
                        "omp_geom_switcher"
                    })
                    .width(combo_w)
                    .selected_text(RichText::new(&switcher_label).strong().color(t.text))
                    .show_ui(ui, |ui| {
                        ui.set_min_width(combo_w.max(220.0));
                        if !geom_list.is_empty() {
                            ui.label(RichText::new("Model geometries").small().weak());
                            for (gid, gname, dim, n_uses) in &geom_list {
                                let is_sel =
                                    view_target == GeomViewTarget::Asset && sel_asset_id == Some(*gid);
                                let (tag, col) = theme::dim_badge(*dim, dark);
                                let uses = if *n_uses == 0 {
                                    "unused".to_string()
                                } else if *n_uses == 1 {
                                    "1 use".to_string()
                                } else {
                                    format!("{n_uses} uses")
                                };
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new(tag).monospace().small().color(col));
                                    if ui
                                        .selectable_label(is_sel, format!("{gname}  ({uses})"))
                                        .clicked()
                                    {
                                        pick_asset = Some(*gid);
                                        ui.close();
                                    }
                                });
                            }
                        }
                        if !standalone_asms.is_empty() {
                            if !geom_list.is_empty() {
                                ui.separator();
                            }
                            ui.label(RichText::new("Assemblies").small().weak());
                            for (ai, aname, n_parts) in &standalone_asms {
                                let is_sel = view_target == GeomViewTarget::Assembly
                                    && d.geom_editor.cad.selected_asm == *ai;
                                ui.horizontal(|ui| {
                                    ui.label(
                                        RichText::new("ASM").monospace().small().color(theme::accent(dark)),
                                    );
                                    if ui
                                        .selectable_label(is_sel, format!("{aname}  ({n_parts} parts)"))
                                        .clicked()
                                    {
                                        pick_asm = Some(*ai);
                                        ui.close();
                                    }
                                });
                            }
                        }
                        if has_model_preview {
                            if !geom_list.is_empty() || !standalone_asms.is_empty() {
                                ui.separator();
                            }
                            let is_sel = view_target == GeomViewTarget::ModelPreview;
                            let lbl = if preview_body_count > 0 {
                                format!("Model bodies ({preview_body_count})")
                            } else {
                                "All model geometry".to_string()
                            };
                            if ui.selectable_label(is_sel, lbl).clicked() {
                                pick_model_preview = true;
                                ui.close();
                            }
                        }
                        ui.separator();
                        if ui.button("+ New 3D CAD part").clicked() {
                            quick_cmd = Some("geom.new_3d");
                            ui.close();
                        }
                        if ui.button("+ New 2D sketch").clicked() {
                            quick_cmd = Some("geom.new_2d");
                            ui.close();
                        }
                        if ui.button("+ New 1D curve").clicked() {
                            quick_cmd = Some("geom.new_1d");
                            ui.close();
                        }
                        if ui.button("Import CAD / mesh…").clicked() {
                            quick_cmd = Some("file.import");
                            ui.close();
                        }
                    });
                });

                if d.geom_editor.solidcraft.browser_collapsed {
                    return;
                }

                // Compact quick-action strip for active asset (Duplicate / Delete / Ghost Model Preview)
                if let Some((aid, _, _)) = sel_asset_meta
                    && view_target == GeomViewTarget::Asset
                {
                    ui.add_space(2.0);
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        if icons::tool_button(ui, ic::COPY, 13.0, "Duplicate geometry asset").clicked() {
                            dup_asset = Some(aid);
                        }
                        if icons::tool_button(ui, ic::TRASH, 13.0, "Delete geometry asset").clicked() {
                            req_delete_asset = Some(aid);
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let on = d.geom_editor.show_model_preview;
                            if ui
                                .add(
                                    egui::Button::selectable(on, RichText::new("Model ghost").small())
                                        .frame_when_inactive(false),
                                )
                                .on_hover_text("Overlay translucent 3D bodies from the model map")
                                .clicked()
                            {
                                toggle_model_preview_overlay = true;
                            }
                        });
                    });
                }

                ui.add_space(2.0);
                ui.separator();

                egui::ScrollArea::vertical()
                    .id_salt("omp_sc_floating_tree_scroll")
                    .max_height(max_h)
                    .show(ui, |ui| {
                        // Case A: Viewing Model Preview (no geometry asset / explicit Model bodies selection)
                        if view_target == GeomViewTarget::ModelPreview
                            || (view_target == GeomViewTarget::Asset
                                && sel_asset_meta.is_none()
                                && d.geom_editor.solidcraft.host.features().is_empty())
                        {
                            if let Some(p) = d.preview.as_ref()
                                && (!p.visuals.is_empty() || !p.cfd.edges.is_empty())
                            {
                                ui.label(
                                    RichText::new(format!("Model 3D preview ({} visual(s))", p.visuals.len()))
                                        .small()
                                        .strong(),
                                );
                                for (vi, v) in p.visuals.iter().take(24).enumerate() {
                                    let name = match v {
                                        omp::assemble::Visual::Body { name, .. }
                                        | omp::assemble::Visual::Mesh { name, .. } => name.as_str(),
                                        _ => "Visual",
                                    };
                                    sc_tree_row(
                                        ui,
                                        egui::Id::unique(("sc_prev_vis", vi)),
                                        &ScTreeRow { depth: 1, icon: "box", label: name, name: true, ..Default::default() },
                                    );
                                }
                                if p.visuals.len() > 24 {
                                    ui.label(
                                        RichText::new(format!("+{} more bodies", p.visuals.len() - 24)).small().weak(),
                                    );
                                }
                                ui.add_space(4.0);
                                ui.label(
                                    RichText::new(
                                        "These bodies come from model components. Use Create or the switcher above to add a CAD part.",
                                    )
                                    .small()
                                    .weak(),
                                );
                            } else {
                                ui.label(
                                    RichText::new("No geometry in this model yet. Use Create or the switcher above.")
                                        .small()
                                        .weak(),
                                );
                            }
                            return;
                        }

                        // Case B: Viewing a standalone Assembly
                        if view_target == GeomViewTarget::Assembly {
                            let ai = d.geom_editor.cad.selected_asm.min(d.project.assemblies.len().saturating_sub(1));
                            if let Some(asm) = d.project.assemblies.get(ai) {
                                let n_inst = asm.instances.len();
                                let n_j = asm.joints.len();
                                let p_cnt = n_inst.to_string();
                                let p_hdr = sc_tree_row(
                                    ui,
                                    egui::Id::unique(("asm_tree_parts", ai)),
                                    &ScTreeRow {
                                        depth: 0,
                                        fold: Some(d.geom_editor.solidcraft.fold_bodies),
                                        icon: "component",
                                        label: "Parts & instances",
                                        count: &p_cnt,
                                        ..Default::default()
                                    },
                                );
                                if p_hdr.fold || p_hdr.clicked {
                                    d.geom_editor.solidcraft.fold_bodies = !d.geom_editor.solidcraft.fold_bodies;
                                }
                                if d.geom_editor.solidcraft.fold_bodies {
                                    let mut click_inst = None;
                                    for (ii, inst) in asm.instances.iter().enumerate() {
                                        let sel = d.geom_editor.cad.selected_inst == Some(ii);
                                        let tag = if inst.fixed { "fixed" } else { "" };
                                        let r = sc_tree_row(
                                            ui,
                                            egui::Id::unique(("asm_tree_inst", ai, ii)),
                                            &ScTreeRow {
                                                depth: 1,
                                                icon: "box",
                                                label: &inst.name,
                                                name: true,
                                                selected: sel,
                                                secondary: tag,
                                                ..Default::default()
                                            },
                                        );
                                        if r.clicked {
                                            click_inst = Some(ii);
                                        }
                                    }
                                    if let Some(ii) = click_inst {
                                        d.geom_editor.cad.selected_inst = Some(ii);
                                        *jump_to_stage = Some(GeomEditorStage::AssemblyMaterials);
                                    }
                                }
                                let j_cnt = n_j.to_string();
                                let j_hdr = sc_tree_row(
                                    ui,
                                    egui::Id::unique(("asm_tree_joints", ai)),
                                    &ScTreeRow {
                                        depth: 0,
                                        fold: Some(d.geom_editor.solidcraft.fold_joints),
                                        icon: "joint",
                                        label: "Joints & mates",
                                        count: &j_cnt,
                                        ..Default::default()
                                    },
                                );
                                if j_hdr.fold || j_hdr.clicked {
                                    d.geom_editor.solidcraft.fold_joints = !d.geom_editor.solidcraft.fold_joints;
                                    *jump_to_stage = Some(GeomEditorStage::AssemblyMaterials);
                                }
                                if d.geom_editor.solidcraft.fold_joints {
                                    for (ji, j) in asm.joints.iter().enumerate() {
                                        let r = sc_tree_row(
                                            ui,
                                            egui::Id::unique(("asm_tree_j", ai, ji)),
                                            &ScTreeRow {
                                                depth: 1,
                                                icon: "joint",
                                                label: &j.name,
                                                name: true,
                                                secondary: j.kind.omp_kind(),
                                                ..Default::default()
                                            },
                                        );
                                        if r.clicked {
                                            *jump_to_stage = Some(GeomEditorStage::AssemblyMaterials);
                                        }
                                    }
                                }
                                ui.add_space(4.0);
                                if ui.small_button("Open assembly inspector").clicked() {
                                    *jump_to_stage = Some(GeomEditorStage::AssemblyMaterials);
                                }
                            }
                            return;
                        }

                        // Case C: Active GeometryAsset / SolidCraft CAD part
                        let is_solidcraft_backed = sel_asset_meta
                            .as_ref()
                            .map(|(_, name, dim)| {
                                *dim == GeomDim::D3 && asset_has_solidcraft(&d.geom_editor.solidcraft, &d.project, name)
                            })
                            .unwrap_or(true);
                        let active_dim = sel_asset_meta.as_ref().map(|(_, _, dim)| *dim).unwrap_or(GeomDim::D3);

                        {
                            let Doc { project, geom_editor, .. } = d;
                            draw_conflict_banner(
                                ui,
                                &mut geom_editor.solidcraft,
                                project,
                                &mut geom_editor.view3d,
                                dark,
                            );
                        }

                        // ---- 1. Document / Geometry Settings (rename, units, Used-by & Bind) ----
                        let units_str = if is_solidcraft_backed {
                            d.geom_editor.solidcraft.host.session.doc.units.clone()
                        } else {
                            "m (SI)".to_string()
                        };
                        let ds_resp = sc_tree_row(
                            ui,
                            egui::Id::unique("sc_tree_doc_settings"),
                            &ScTreeRow {
                                depth: 0,
                                fold: Some(d.geom_editor.solidcraft.fold_doc_settings),
                                icon: "table",
                                label: "Geometry settings",
                                secondary: &units_str,
                                ..Default::default()
                            },
                        );
                        if ds_resp.fold || ds_resp.clicked {
                            d.geom_editor.solidcraft.fold_doc_settings = !d.geom_editor.solidcraft.fold_doc_settings;
                        }
                        if d.geom_editor.solidcraft.fold_doc_settings {
                            let cur_name = sel_asset_meta
                                .as_ref()
                                .map(|(_, n, _)| n.clone())
                                .unwrap_or_else(|| d.geom_editor.solidcraft.part_name.clone());
                            if d.geom_editor.solidcraft.rename_for != cur_name {
                                d.geom_editor.solidcraft.rename_for = cur_name.clone();
                                d.geom_editor.solidcraft.rename_buf = cur_name.clone();
                            }
                            ui.indent("sc_doc_settings_indent", |ui| {
                                ui.horizontal(|ui| {
                                    ui.label(RichText::new("Name").small().color(t.text_dim));
                                    let r = ui.add(
                                        egui::TextEdit::singleline(&mut d.geom_editor.solidcraft.rename_buf)
                                            .desired_width((card_w - 86.0).max(90.0)),
                                    );
                                    if r.lost_focus() {
                                        if ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                                            d.geom_editor.solidcraft.rename_buf = cur_name.clone();
                                        } else {
                                            let want = d.geom_editor.solidcraft.rename_buf.trim().to_string();
                                            if !want.is_empty() && want != cur_name {
                                                if is_solidcraft_backed {
                                                    let Doc { project, geom_editor, .. } = d;
                                                    match geom_editor.solidcraft.rename_part(project, &want) {
                                                        Ok(true) => {
                                                            out.changed = true;
                                                            out.discrete_commit = true;
                                                            geom_editor.solidcraft.set_status(
                                                                format!("Renamed to '{want}'"),
                                                                false,
                                                            );
                                                        }
                                                        Ok(false) => {}
                                                        Err(e) => geom_editor.solidcraft.set_status(e, true),
                                                    }
                                                } else if let Some(aid) = sel_asset_id
                                                    && let Some(g) = d.project.geometry_mut(aid)
                                                {
                                                    g.name = want.clone();
                                                    d.geom_editor.solidcraft.part_name = want.clone();
                                                    out.changed = true;
                                                    out.discrete_commit = true;
                                                }
                                            }
                                            d.geom_editor.solidcraft.rename_for.clear();
                                        }
                                    }
                                });
                                if let Some(aid) = sel_asset_id {
                                    let Doc { project, geom_editor, .. } = d;
                                    let (ch, dc, sel_c) = used_by_and_bind_ui(ui, project, geom_editor, aid);
                                    out.changed |= ch;
                                    out.discrete_commit |= dc;
                                    if sel_c.is_some() {
                                        out.select_comp = sel_c;
                                    }
                                }
                            });
                        }

                        // ---- 2. Named Views (3D / 1D only) ----
                        if active_dim != GeomDim::D2 {
                            let nv_count = (7 + d.geom_editor.solidcraft.saved_views.len()).to_string();
                            let nv_resp = sc_tree_row(
                                ui,
                                egui::Id::unique("sc_tree_named_views"),
                                &ScTreeRow {
                                    depth: 0,
                                    fold: Some(d.geom_editor.solidcraft.fold_named_views),
                                    icon: "view",
                                    label: "Named views",
                                    count: &nv_count,
                                    ..Default::default()
                                },
                            );
                            if nv_resp.fold || nv_resp.clicked {
                                d.geom_editor.solidcraft.fold_named_views = !d.geom_editor.solidcraft.fold_named_views;
                            }
                            if d.geom_editor.solidcraft.fold_named_views {
                                let sc_bounds = d.geom_editor.solidcraft.bounds.or(d.geom_editor.eval_bounds);
                                for (key, lbl) in [
                                    ("iso", "Home (Iso)"),
                                    ("front", "Front"),
                                    ("back", "Back"),
                                    ("right", "Right"),
                                    ("left", "Left"),
                                    ("top", "Top"),
                                    ("bottom", "Bottom"),
                                ] {
                                    let r = sc_tree_row(
                                        ui,
                                        egui::Id::unique(("sc_tree_nv_std", key)),
                                        &ScTreeRow { depth: 1, icon: "view", label: lbl, ..Default::default() },
                                    );
                                    if r.clicked {
                                        geom_nav::standard_view(&mut d.geom_editor.view3d, key);
                                        if key == "iso"
                                            && let Some(b) = sc_bounds
                                        {
                                            geom_nav::fit(&mut d.geom_editor.view3d, b);
                                        }
                                    }
                                }
                                let mut apply_saved: Option<usize> = None;
                                for (vi, sv) in d.geom_editor.solidcraft.saved_views.iter().enumerate() {
                                    let r = sc_tree_row(
                                        ui,
                                        egui::Id::unique(("sc_tree_nv_usr", vi)),
                                        &ScTreeRow {
                                            depth: 1,
                                            icon: "view",
                                            label: &sv.name,
                                            name: true,
                                            ..Default::default()
                                        },
                                    );
                                    if r.clicked {
                                        apply_saved = Some(vi);
                                    }
                                }
                                if let Some(vi) = apply_saved
                                    && let Some(sv) = d.geom_editor.solidcraft.saved_views.get(vi).cloned()
                                {
                                    d.geom_editor.view3d.yaw = sv.yaw;
                                    d.geom_editor.view3d.pitch = sv.pitch;
                                    d.geom_editor.view3d.dist = sv.dist;
                                    d.geom_editor.view3d.target = sv.target;
                                    d.geom_editor.view3d.ortho = sv.ortho;
                                    d.geom_editor.solidcraft.set_status(format!("Applied named view '{}'", sv.name), false);
                                }
                            }
                        }

                        // ---- 3. Origin (3D SolidCraft only) ----
                        if is_solidcraft_backed {
                            let sc = &mut d.geom_editor.solidcraft;
                            let orig_resp = sc_tree_row(
                                ui,
                                egui::Id::unique("sc_tree_origin"),
                                &ScTreeRow {
                                    depth: 0,
                                    fold: Some(sc.fold_origin),
                                    eye: Some(sc.origin_visible),
                                    icon: "origin",
                                    label: "Origin",
                                    ..Default::default()
                                },
                            );
                            if orig_resp.fold || orig_resp.clicked {
                                sc.fold_origin = !sc.fold_origin;
                            }
                            if orig_resp.eye {
                                sc.origin_visible = !sc.origin_visible;
                                sc.origin_vis.fill(sc.origin_visible);
                            }
                            if sc.fold_origin {
                                let origin_items: [(&str, &str, Option<&str>); 7] = [
                                    ("XY Plane", "plane", Some("xy")),
                                    ("YZ Plane", "plane", Some("yz")),
                                    ("XZ Plane", "plane", Some("xz")),
                                    ("X Axis", "axis", None),
                                    ("Y Axis", "axis", None),
                                    ("Z Axis", "axis", None),
                                    ("Origin Point", "point", None),
                                ];
                                for (oi, (lbl, icon, plane_opt)) in origin_items.iter().enumerate() {
                                    let vis = sc.origin_visible && sc.origin_vis[oi];
                                    let r = sc_tree_row(
                                        ui,
                                        egui::Id::unique(("sc_tree_origin_item", oi)),
                                        &ScTreeRow {
                                            depth: 1,
                                            eye: Some(vis),
                                            icon,
                                            label: lbl,
                                            dim: !vis,
                                            selected: plane_opt.is_some_and(|pl| sc.sketch_plane == pl),
                                            ..Default::default()
                                        },
                                    );
                                    if r.eye {
                                        sc.origin_vis[oi] = !sc.origin_vis[oi];
                                        if sc.origin_vis[oi] {
                                            sc.origin_visible = true;
                                        }
                                    }
                                    if r.clicked
                                        && let Some(pl) = plane_opt
                                    {
                                        sc.sketch_plane = (*pl).to_string();
                                        sc.set_status(
                                            format!("Selected {lbl} (double-click or click 'New sketch' to sketch)"),
                                            false,
                                        );
                                    }
                                    if r.double
                                        && let Some(pl) = plane_opt
                                    {
                                        sc.sketch_plane = (*pl).to_string();
                                        match sc.host.execute("sketch.create", json!({ "plane": pl })) {
                                            Ok(_) => {
                                                sc.ribbon.active_tab = "SKETCH".to_string();
                                                sc.ribbon.active_tool = Some("sketch.rect".to_string());
                                                sc.inspector_tab = 0;
                                                *jump_to_stage = Some(GeomEditorStage::SketchCad);
                                                sc.set_status(format!("Created sketch on {lbl}"), false);
                                            }
                                            Err(e) => sc.set_status(e, true),
                                        }
                                    }
                                }
                                ui.indent("sc_origin_sketch_btn", |ui| {
                                    if ui
                                        .small_button(format!("New sketch on {}", sc.sketch_plane.to_uppercase()))
                                        .on_hover_text("Start a 2D sketch on the selected construction plane")
                                        .clicked()
                                    {
                                        *jump_to_stage = Some(GeomEditorStage::SketchCad);
                                        pending_cmds.push("sketch.create".into());
                                    }
                                });
                            }
                        }

                        // ---- 4. Bodies / Features ----
                        if is_solidcraft_backed {
                            let Doc { project, geom_editor, .. } = d;
                            let sc = &mut geom_editor.solidcraft;
                            let view3d = &mut geom_editor.view3d;
                            let density = sc.resolve_density(project);
                            let feats = sc.host.features();

                            // 4a. SolidCraft Bodies
                            let bodies_count = sc.cached_bodies.len().to_string();
                            let any_body_vis = sc.cached_bodies.iter().any(|b| !sc.hidden_bodies.contains(&b.name));
                            let b_hdr = sc_tree_row(
                                ui,
                                egui::Id::unique("sc_tree_bodies"),
                                &ScTreeRow {
                                    depth: 0,
                                    fold: Some(sc.fold_bodies),
                                    eye: (!sc.cached_bodies.is_empty()).then_some(any_body_vis),
                                    icon: "folder",
                                    label: "Bodies",
                                    count: &bodies_count,
                                    ..Default::default()
                                },
                            );
                            if b_hdr.fold || b_hdr.clicked {
                                sc.fold_bodies = !sc.fold_bodies;
                            }
                            if b_hdr.eye {
                                if any_body_vis {
                                    for b in &sc.cached_bodies {
                                        sc.hidden_bodies.insert(b.name.clone());
                                    }
                                } else {
                                    sc.hidden_bodies.clear();
                                }
                                sc.invalidate_preview();
                            }
                            if sc.fold_bodies {
                                if sc.cached_bodies.is_empty() {
                                    ui.indent("sc_no_bodies", |ui| {
                                        ui.label(RichText::new("No bodies yet").small().weak());
                                    });
                                }
                                let rows: Vec<(String, f64, bool)> = sc
                                    .cached_bodies
                                    .iter()
                                    .map(|b| (b.name.clone(), b.volume_m3 * density, b.is_surface))
                                    .collect();
                                let mut toggled = false;
                                let mut isolate: Option<usize> = None;
                                let mut zoom: Option<usize> = None;
                                let mut show_all = false;
                                let mut delete: Option<String> = None;
                                for (bi, (name, mass, is_surf)) in rows.iter().enumerate() {
                                    let sel = sc.selected_body == bi;
                                    let vis = !sc.hidden_bodies.contains(name);
                                    let mass_str = format!("{mass:.3} kg");
                                    let rr = sc_tree_row(
                                        ui,
                                        egui::Id::unique(("sc_tree_body", bi, name.as_str())),
                                        &ScTreeRow {
                                            depth: 1,
                                            eye: Some(vis),
                                            icon: if *is_surf { "surface" } else { "box" },
                                            label: name,
                                            name: true,
                                            selected: sel,
                                            dim: !vis,
                                            secondary: &mass_str,
                                            ..Default::default()
                                        },
                                    );
                                    if rr.eye {
                                        if vis {
                                            sc.hidden_bodies.insert(name.clone());
                                        } else {
                                            sc.hidden_bodies.remove(name);
                                        }
                                        toggled = true;
                                    }
                                    if rr.clicked {
                                        sc.selected_body = bi;
                                    }
                                    if rr.double {
                                        zoom = Some(bi);
                                    }
                                    if let Some(resp) = rr.resp {
                                        resp.context_menu(|ui| {
                                            if ui.button("Zoom to").clicked() {
                                                zoom = Some(bi);
                                                ui.close();
                                            }
                                            if ui.button("Isolate").clicked() {
                                                isolate = Some(bi);
                                                ui.close();
                                            }
                                            if ui.button("Show all").clicked() {
                                                show_all = true;
                                                ui.close();
                                            }
                                            if ui.button("Move…").clicked() {
                                                sc.selected_body = bi;
                                                sc.ribbon.active_tool = Some("solid.move".into());
                                                *jump_to_stage = Some(GeomEditorStage::SketchCad);
                                                ui.close();
                                            }
                                            ui.separator();
                                            if ui.button("Delete body").clicked() {
                                                delete = Some(name.clone());
                                                ui.close();
                                            }
                                        });
                                    }
                                }
                                if let Some(bi) = isolate {
                                    sc.hidden_bodies = rows
                                        .iter()
                                        .enumerate()
                                        .filter(|(i, _)| *i != bi)
                                        .map(|(_, r)| r.0.clone())
                                        .collect();
                                    sc.selected_body = bi;
                                    toggled = true;
                                }
                                if show_all {
                                    sc.hidden_bodies.clear();
                                    toggled = true;
                                }
                                if let Some(bi) = zoom
                                    && let Some(b) = sc.cached_bodies.get(bi)
                                {
                                    let bb = (b.bbox_min_m, b.bbox_max_m);
                                    sc.selected_body = bi;
                                    geom_nav::fit(view3d, bb);
                                }
                                if toggled {
                                    sc.invalidate_preview();
                                }
                                if let Some(nm) = delete {
                                    sc.run("solid.remove", json!({ "bodies": [nm.clone()] }), format!("Removed body '{nm}'"));
                                }
                                if let Some((faces_count, edges_count, volume_m3)) =
                                    sc.cached_bodies.get(sc.selected_body).map(|b| (b.faces_count, b.edges_count, b.volume_m3))
                                {
                                    let mass = volume_m3 * density;
                                    ui.indent("sc_body_props_indent", |ui| {
                                        ui.label(
                                            RichText::new(format!(
                                                "{faces_count}F {edges_count}E · V={volume_m3:.3e} m³ · m={mass:.3} kg"
                                            ))
                                            .small()
                                            .color(t.text_dim),
                                        );
                                        ui.horizontal_wrapped(|ui| {
                                            ui.checkbox(&mut sc.gizmo_on, RichText::new("Gizmo").small());
                                        });
                                    });
                                }
                            }

                            // 4b. SolidCraft Sketches
                            let sketches: Vec<_> = feats.iter().filter(|f| f.kind.contains("Sketch")).collect();
                            let sk_count = sketches.len().to_string();
                            let sk_hdr = sc_tree_row(
                                ui,
                                egui::Id::unique("sc_tree_sketches"),
                                &ScTreeRow {
                                    depth: 0,
                                    fold: Some(sc.fold_sketches),
                                    icon: "sketch",
                                    label: "Sketches",
                                    count: &sk_count,
                                    ..Default::default()
                                },
                            );
                            if sk_hdr.fold || sk_hdr.clicked {
                                sc.fold_sketches = !sc.fold_sketches;
                            }
                            if sc.fold_sketches {
                                if sc.host.active_sketch().is_some() {
                                    ui.indent("sc_active_sk_ind", |ui| {
                                        ui.horizontal(|ui| {
                                            ui.label(RichText::new("Sketch active").small().color(theme::accent(dark)));
                                            if ui.small_button("Finish").clicked() {
                                                pending_cmds.push("sketch.finish".into());
                                            }
                                        });
                                    });
                                }
                                for f in &sketches {
                                    let sel = sc.ribbon.selected_feature == Some(f.id);
                                    let rr = sc_tree_row(
                                        ui,
                                        egui::Id::unique(("sc_tree_sk", f.id)),
                                        &ScTreeRow {
                                            depth: 1,
                                            eye: Some(!f.suppressed),
                                            icon: "sketch",
                                            label: &f.name,
                                            name: true,
                                            selected: sel,
                                            dim: f.suppressed || f.rolled_back,
                                            ..Default::default()
                                        },
                                    );
                                    if rr.eye {
                                        sc.run(
                                            "timeline.suppress",
                                            json!({ "feature": f.id, "suppressed": !f.suppressed }),
                                            format!("{} '{}'", if f.suppressed { "Unsuppressed" } else { "Suppressed" }, f.name),
                                        );
                                    }
                                    if rr.clicked {
                                        sc.ribbon.selected_feature = Some(f.id);
                                    }
                                    if rr.double {
                                        match sc.host.execute("sketch.edit", json!({ "sketch": f.id })) {
                                            Ok(_) => {
                                                sc.ribbon.active_tab = "SKETCH".to_string();
                                                *jump_to_stage = Some(GeomEditorStage::SketchCad);
                                                sc.set_status(format!("Editing sketch '{}'", f.name), false);
                                            }
                                            Err(e) => sc.set_status(format!("sketch.edit: {e}"), true),
                                        }
                                    }
                                    if let Some(pos) = rr.secondary {
                                        sc.ribbon.selected_feature = Some(f.id);
                                        sc.ribbon.timeline_menu = Some((f.id, pos));
                                        sc.menu_seen = false;
                                    }
                                }
                            }

                            // 4c. SolidCraft Construction
                            let constr: Vec<_> = feats
                                .iter()
                                .filter(|f| {
                                    f.kind.contains("Plane")
                                        || f.kind.contains("Axis")
                                        || f.kind.contains("Point")
                                        || f.kind.contains("Construct")
                                })
                                .collect();
                            if !constr.is_empty() {
                                let cn_count = constr.len().to_string();
                                let cn_hdr = sc_tree_row(
                                    ui,
                                    egui::Id::unique("sc_tree_construction"),
                                    &ScTreeRow {
                                        depth: 0,
                                        fold: Some(sc.fold_construction),
                                        icon: "plane",
                                        label: "Construction",
                                        count: &cn_count,
                                        ..Default::default()
                                    },
                                );
                                if cn_hdr.fold || cn_hdr.clicked {
                                    sc.fold_construction = !sc.fold_construction;
                                }
                                if sc.fold_construction {
                                    for f in &constr {
                                        let sel = sc.ribbon.selected_feature == Some(f.id);
                                        let icon = if f.kind.contains("Axis") {
                                            "axis"
                                        } else if f.kind.contains("Point") {
                                            "point"
                                        } else {
                                            "plane"
                                        };
                                        let rr = sc_tree_row(
                                            ui,
                                            egui::Id::unique(("sc_tree_cn", f.id)),
                                            &ScTreeRow {
                                                depth: 1,
                                                eye: Some(!f.suppressed),
                                                icon,
                                                label: &f.name,
                                                name: true,
                                                selected: sel,
                                                dim: f.suppressed || f.rolled_back,
                                                ..Default::default()
                                            },
                                        );
                                        if rr.eye {
                                            sc.run(
                                                "timeline.suppress",
                                                json!({ "feature": f.id, "suppressed": !f.suppressed }),
                                                format!("{} '{}'", if f.suppressed { "Unsuppressed" } else { "Suppressed" }, f.name),
                                            );
                                        }
                                        if rr.clicked {
                                            sc.ribbon.selected_feature = Some(f.id);
                                        }
                                        if rr.double {
                                            sc.begin_edit(f.id);
                                            *jump_to_stage = Some(GeomEditorStage::SketchCad);
                                        }
                                    }
                                }
                            }
                        } else if let Some(aid) = sel_asset_id {
                            // 4-OMP: Parametric / Imported GeometryAsset Features directly in the Model Tree!
                            let mut feat_rows: Vec<(usize, u32, String, &'static str, bool)> = d
                                .project
                                .geometry(aid)
                                .map(|g| {
                                    g.features
                                        .iter()
                                        .enumerate()
                                        .map(|(i, f)| {
                                            let lbl = if f.name.trim().is_empty() {
                                                geom_op_name(&f.shape).to_string()
                                            } else {
                                                f.name.clone()
                                            };
                                            (i, f.id, lbl, geom_op_name(&f.shape), f.enabled)
                                        })
                                        .collect()
                                })
                                .unwrap_or_default();
                            let f_cnt = feat_rows.len().to_string();
                            let f_hdr = sc_tree_row(
                                ui,
                                egui::Id::unique(("omp_tree_features", aid)),
                                &ScTreeRow {
                                    depth: 0,
                                    fold: Some(d.geom_editor.solidcraft.fold_bodies),
                                    icon: if active_dim == GeomDim::D2 { "sketch" } else { "folder" },
                                    label: "Features",
                                    count: &f_cnt,
                                    ..Default::default()
                                },
                            );
                            if f_hdr.fold || f_hdr.clicked {
                                d.geom_editor.solidcraft.fold_bodies = !d.geom_editor.solidcraft.fold_bodies;
                            }
                            if d.geom_editor.solidcraft.fold_bodies {
                                let n_feats = feat_rows.len();
                                let mut toggle_eye: Option<usize> = None;
                                let mut mv_feat: Option<(usize, isize)> = None;
                                let mut dup_feat: Option<usize> = None;
                                let mut del_feat: Option<usize> = None;
                                let mut add_tpl: Option<(&'static str, omp::geom::GeomOp, omp::geom::BoolOpOrMod)> = None;

                                if feat_rows.is_empty() {
                                    ui.indent(("omp_no_feats", aid), |ui| {
                                        ui.label(RichText::new("No features yet").small().weak());
                                    });
                                }
                                for (i, fid, lbl, op_lbl, enabled) in feat_rows.drain(..) {
                                    let sel = d.geom_editor.selected_feature == Some(i);
                                    let icon = if active_dim == GeomDim::D2 {
                                        "sketch"
                                    } else if active_dim == GeomDim::D1 {
                                        "axis"
                                    } else {
                                        "box"
                                    };
                                    let rr = sc_tree_row(
                                        ui,
                                        egui::Id::unique(("omp_tree_feat", aid, fid)),
                                        &ScTreeRow {
                                            depth: 1,
                                            eye: Some(enabled),
                                            icon,
                                            label: &lbl,
                                            name: true,
                                            selected: sel,
                                            dim: !enabled,
                                            secondary: op_lbl,
                                            ..Default::default()
                                        },
                                    );
                                    if rr.eye {
                                        toggle_eye = Some(i);
                                    }
                                    if rr.clicked || rr.double {
                                        d.geom_editor.selected_feature = Some(i);
                                        d.geom_editor.cad_feature_inspector_open = true;
                                        d.geom_editor.solidcraft.ribbon.active_tool = None;
                                        d.geom_editor.solidcraft.edit_feature = None;
                                        *jump_to_stage = Some(GeomEditorStage::SketchCad);
                                    }
                                    if let Some(resp) = rr.resp {
                                        resp.context_menu(|ui| {
                                            if ui.button("Edit feature").clicked() {
                                                d.geom_editor.selected_feature = Some(i);
                                                d.geom_editor.cad_feature_inspector_open = true;
                                                *jump_to_stage = Some(GeomEditorStage::SketchCad);
                                                ui.close();
                                            }
                                            if i > 0 && ui.button("Move up").clicked() {
                                                mv_feat = Some((i, -1));
                                                ui.close();
                                            }
                                            if i + 1 < n_feats && ui.button("Move down").clicked() {
                                                mv_feat = Some((i, 1));
                                                ui.close();
                                            }
                                            if ui.button("Duplicate").clicked() {
                                                dup_feat = Some(i);
                                                ui.close();
                                            }
                                            ui.separator();
                                            if ui.button("Delete").clicked() {
                                                del_feat = Some(i);
                                                ui.close();
                                            }
                                        });
                                    }
                                }
                                ui.indent(("omp_add_feat_btn", aid), |ui| {
                                    ui.menu_button(RichText::new("+ Add feature").small(), |ui| {
                                        for (label, shape, op) in feature_templates(active_dim) {
                                            if ui.button(label).clicked() {
                                                add_tpl = Some((label, shape, op));
                                                ui.close();
                                            }
                                        }
                                    });
                                });
                                if let Some(g) = d.project.geometry_mut(aid) {
                                    if let Some(i) = toggle_eye
                                        && let Some(f) = g.features.get_mut(i)
                                    {
                                        f.enabled = !f.enabled;
                                        out.changed = true;
                                        out.discrete_commit = true;
                                    }
                                    if let Some((i, dir)) = mv_feat {
                                        let j = (i as isize + dir) as usize;
                                        if j < g.features.len() {
                                            g.features.swap(i, j);
                                            d.geom_editor.selected_feature = Some(j);
                                            out.changed = true;
                                            out.discrete_commit = true;
                                        }
                                    }
                                    if let Some(i) = dup_feat
                                        && i < g.features.len()
                                    {
                                        let mut copy = g.features[i].clone();
                                        let nid = g.alloc_feature_id();
                                        copy.id = nid;
                                        copy.name = format!("{} copy", copy.name);
                                        g.features.insert(i + 1, copy);
                                        d.geom_editor.selected_feature = Some(i + 1);
                                        d.geom_editor.cad_feature_inspector_open = true;
                                        out.changed = true;
                                        out.discrete_commit = true;
                                    }
                                    if let Some(i) = del_feat
                                        && i < g.features.len()
                                    {
                                        let removed_id = g.features[i].id;
                                        g.features.remove(i);
                                        if d.geom_editor.pick_mode == GeomPickMode::PickFeatureEdges(removed_id) {
                                            d.geom_editor.pick_mode = GeomPickMode::None;
                                        }
                                        d.geom_editor.selected_feature =
                                            (!g.features.is_empty()).then(|| i.min(g.features.len() - 1));
                                        out.changed = true;
                                        out.discrete_commit = true;
                                    }
                                    if let Some((label, shape, op)) = add_tpl {
                                        let nid = g.alloc_feature_id();
                                        let name = format!("{label}{nid}");
                                        g.features.push(GeomFeature {
                                            id: nid,
                                            name,
                                            enabled: true,
                                            op,
                                            region: None,
                                            shape,
                                        });
                                        d.geom_editor.selected_feature = Some(g.features.len() - 1);
                                        d.geom_editor.cad_feature_inspector_open = true;
                                        *jump_to_stage = Some(GeomEditorStage::SketchCad);
                                        out.changed = true;
                                        out.discrete_commit = true;
                                    }
                                }
                            }
                        }

                        // ---- 5. Assembly & Joints ----
                        let sc_joints = d.geom_editor.solidcraft.host.joints_si();
                        let sc_comps = d.geom_editor.solidcraft.host.components();
                        let matching_asm_idx = sel_asset_meta
                            .as_ref()
                            .and_then(|(_, nm, _)| d.project.assemblies.iter().position(|a| &a.name == nm))
                            .or_else(|| (!d.project.assemblies.is_empty()).then_some(d.geom_editor.cad.selected_asm.min(d.project.assemblies.len() - 1)));
                        let asm_j_count = matching_asm_idx
                            .and_then(|i| d.project.assemblies.get(i))
                            .map(|a| a.joints.len())
                            .unwrap_or(0)
                            .max(sc_joints.len());
                        let j_count = asm_j_count.to_string();
                        let j_hdr = sc_tree_row(
                            ui,
                            egui::Id::unique("sc_tree_joints"),
                            &ScTreeRow {
                                depth: 0,
                                fold: Some(d.geom_editor.solidcraft.fold_joints),
                                icon: "joint",
                                label: "Assembly & joints",
                                count: &j_count,
                                selected: d.geom_editor.stage == GeomEditorStage::AssemblyMaterials,
                                ..Default::default()
                            },
                        );
                        if j_hdr.fold {
                            d.geom_editor.solidcraft.fold_joints = !d.geom_editor.solidcraft.fold_joints;
                        } else if j_hdr.clicked {
                            d.geom_editor.solidcraft.fold_joints = !d.geom_editor.solidcraft.fold_joints;
                            if let Some(ai) = matching_asm_idx {
                                d.geom_editor.cad.selected_asm = ai;
                            }
                            *jump_to_stage = Some(GeomEditorStage::AssemblyMaterials);
                        }
                        if d.geom_editor.solidcraft.fold_joints {
                            for c in &sc_comps {
                                let r = sc_tree_row(
                                    ui,
                                    egui::Id::unique(("sc_tree_comp", c.id)),
                                    &ScTreeRow { depth: 1, icon: "component", label: &c.name, name: true, ..Default::default() },
                                );
                                if r.clicked {
                                    *jump_to_stage = Some(GeomEditorStage::AssemblyMaterials);
                                }
                            }
                            if let Some(ai) = matching_asm_idx
                                && let Some(asm) = d.project.assemblies.get(ai)
                            {
                                for (ji, j) in asm.joints.iter().enumerate() {
                                    let r = sc_tree_row(
                                        ui,
                                        egui::Id::unique(("sc_tree_asm_jnt", ai, ji)),
                                        &ScTreeRow {
                                            depth: 1,
                                            icon: "joint",
                                            label: &j.name,
                                            name: true,
                                            secondary: j.kind.omp_kind(),
                                            ..Default::default()
                                        },
                                    );
                                    if r.clicked {
                                        d.geom_editor.cad.selected_asm = ai;
                                        *jump_to_stage = Some(GeomEditorStage::AssemblyMaterials);
                                    }
                                }
                            } else {
                                for j in &sc_joints {
                                    let r = sc_tree_row(
                                        ui,
                                        egui::Id::unique(("sc_tree_jnt", j.id)),
                                        &ScTreeRow {
                                            depth: 1,
                                            icon: "joint",
                                            label: &j.name,
                                            name: true,
                                            secondary: &j.kind,
                                            dim: j.suppressed,
                                            ..Default::default()
                                        },
                                    );
                                    if r.clicked {
                                        *jump_to_stage = Some(GeomEditorStage::AssemblyMaterials);
                                    }
                                }
                            }
                            ui.indent("sc_joints_btn", |ui| {
                                if ui.small_button("Edit assembly & joints").clicked() {
                                    if is_solidcraft_backed && !d.geom_editor.solidcraft.cached_bodies.is_empty() {
                                        let Doc { project, geom_editor, .. } = d;
                                        let idx = store_assembly(&mut geom_editor.solidcraft, project, false);
                                        geom_editor.cad.selected_asm = idx;
                                        out.changed = true;
                                        out.discrete_commit = true;
                                    }
                                    *jump_to_stage = Some(GeomEditorStage::AssemblyMaterials);
                                }
                            });
                        }

                        // ---- 6. Regions (GeometryAsset) ----
                        if let Some(aid) = sel_asset_id {
                            let reg_rows: Vec<(String, Option<[u8; 3]>)> = d
                                .project
                                .geometry(aid)
                                .map(|g| g.regions.iter().map(|r| (r.name.clone(), r.color)).collect())
                                .unwrap_or_default();
                            let r_cnt = reg_rows.len().to_string();
                            let r_hdr = sc_tree_row(
                                ui,
                                egui::Id::unique(("omp_tree_regions", aid)),
                                &ScTreeRow {
                                    depth: 0,
                                    fold: Some(d.geom_editor.solidcraft.fold_regions),
                                    icon: "material",
                                    label: "Regions",
                                    count: &r_cnt,
                                    ..Default::default()
                                },
                            );
                            if r_hdr.fold {
                                d.geom_editor.solidcraft.fold_regions = !d.geom_editor.solidcraft.fold_regions;
                            } else if r_hdr.clicked {
                                d.geom_editor.solidcraft.fold_regions = !d.geom_editor.solidcraft.fold_regions;
                                d.geom_editor.step = GeomStep::Setup;
                                *jump_to_stage = Some(GeomEditorStage::MeshingInterfaces);
                            }
                            if d.geom_editor.solidcraft.fold_regions {
                                for (ri, (rname, rcol)) in reg_rows.iter().enumerate() {
                                    let sw = rcol.map(|c| Color32::from_rgb(c[0], c[1], c[2]));
                                    let rr = sc_tree_row(
                                        ui,
                                        egui::Id::unique(("omp_tree_reg", aid, ri)),
                                        &ScTreeRow {
                                            depth: 1,
                                            icon: "material",
                                            label: if rname.is_empty() { "(unnamed)" } else { rname },
                                            name: true,
                                            swatch: sw,
                                            ..Default::default()
                                        },
                                    );
                                    if rr.clicked {
                                        d.geom_editor.step = GeomStep::Setup;
                                        *jump_to_stage = Some(GeomEditorStage::MeshingInterfaces);
                                    }
                                }
                                ui.indent(("omp_add_reg_btn", aid), |ui| {
                                    if ui.small_button("+ Add region").clicked()
                                        && let Some(g) = d.project.geometry_mut(aid)
                                    {
                                        let mut n = g.regions.len() + 1;
                                        while g.regions.iter().any(|r| r.name == format!("region_{n}")) {
                                            n += 1;
                                        }
                                        let palette = [[110, 175, 240], [235, 145, 85], [110, 210, 140], [210, 130, 225]];
                                        g.regions.push(RegionTag {
                                            name: format!("region_{n}"),
                                            color: Some(palette[(n - 1) % palette.len()]),
                                            note: String::new(),
                                        });
                                        d.geom_editor.step = GeomStep::Setup;
                                        *jump_to_stage = Some(GeomEditorStage::MeshingInterfaces);
                                        out.changed = true;
                                        out.discrete_commit = true;
                                    }
                                });
                            }

                            // ---- 7. Interfaces (GeometryAsset, with inline pick trigger) ----
                            let iface_rows: Vec<(String, GeomEntityKind, usize, Option<usize>)> = d
                                .project
                                .geometry(aid)
                                .map(|g| {
                                    g.interfaces
                                        .iter()
                                        .map(|iface| {
                                            let res_n = d
                                                .geom_editor
                                                .resolved_ifaces
                                                .iter()
                                                .find(|r| r.name == iface.name)
                                                .map(|r| r.nodes.len());
                                            (iface.name.clone(), iface.entity_kind, iface.selectors.len(), res_n)
                                        })
                                        .collect()
                                })
                                .unwrap_or_default();
                            let i_cnt = iface_rows.len().to_string();
                            let i_hdr = sc_tree_row(
                                ui,
                                egui::Id::unique(("omp_tree_ifaces", aid)),
                                &ScTreeRow {
                                    depth: 0,
                                    fold: Some(d.geom_editor.solidcraft.fold_interfaces),
                                    icon: "surface",
                                    label: "Interfaces",
                                    count: &i_cnt,
                                    selected: d.geom_editor.stage == GeomEditorStage::MeshingInterfaces
                                        && d.geom_editor.step == GeomStep::Setup,
                                    ..Default::default()
                                },
                            );
                            if i_hdr.fold {
                                d.geom_editor.solidcraft.fold_interfaces = !d.geom_editor.solidcraft.fold_interfaces;
                            } else if i_hdr.clicked {
                                d.geom_editor.solidcraft.fold_interfaces = !d.geom_editor.solidcraft.fold_interfaces;
                                d.geom_editor.step = GeomStep::Setup;
                                *jump_to_stage = Some(GeomEditorStage::MeshingInterfaces);
                            }
                            if d.geom_editor.solidcraft.fold_interfaces {
                                for (ii, (iname, ekind, n_sel, res_n)) in iface_rows.iter().enumerate() {
                                    let is_sel = d.geom_editor.selected_iface.as_deref() == Some(iname.as_str());
                                    let badge = if let Some(rn) = res_n {
                                        format!("{rn} nodes")
                                    } else {
                                        format!("{n_sel} rule{}", if *n_sel == 1 { "" } else { "s" })
                                    };
                                    let pick_for_kind = match (active_dim, *ekind) {
                                        (GeomDim::D1, _) | (_, GeomEntityKind::Point) => GeomPickMode::PickPoint,
                                        (GeomDim::D2, _) | (_, GeomEntityKind::Line) => GeomPickMode::PickEdge,
                                        _ => GeomPickMode::PickFace,
                                    };
                                    let picking_this = is_sel && d.geom_editor.pick_mode == pick_for_kind;
                                    ui.horizontal(|ui| {
                                        ui.spacing_mut().item_spacing.x = 2.0;
                                        let row_w = (ui.available_width() - 24.0).max(110.0);
                                        let rr = ui
                                            .allocate_ui(vec2(row_w, 22.0), |ui| {
                                                sc_tree_row(
                                                    ui,
                                                    egui::Id::unique(("omp_tree_iface", aid, ii)),
                                                    &ScTreeRow {
                                                        depth: 1,
                                                        icon: match ekind {
                                                            GeomEntityKind::Point => "point",
                                                            GeomEntityKind::Line => "axis",
                                                            _ => "surface",
                                                        },
                                                        label: if iname.is_empty() { "(unnamed)" } else { iname },
                                                        name: true,
                                                        selected: is_sel,
                                                        secondary: &badge,
                                                        ..Default::default()
                                                    },
                                                )
                                            })
                                            .inner;
                                        if rr.clicked {
                                            d.geom_editor.selected_iface = Some(iname.clone());
                                            d.geom_editor.step = GeomStep::Setup;
                                            d.geom_editor.node_edit = false;
                                            *jump_to_stage = Some(GeomEditorStage::MeshingInterfaces);
                                        }
                                        let pick_tip = match pick_for_kind {
                                            GeomPickMode::PickFace => "Pick faces in viewport",
                                            GeomPickMode::PickEdge => "Pick edges in viewport",
                                            _ => "Pick points in viewport",
                                        };
                                        let pick_btn = egui::Button::selectable(
                                            picking_this,
                                            icons::atom_sized(icons::views::TARGET, 12.0),
                                        )
                                        .frame_when_inactive(false);
                                        if ui.add(pick_btn).on_hover_text(pick_tip).clicked() {
                                            d.geom_editor.selected_iface = Some(iname.clone());
                                            d.geom_editor.step = GeomStep::Setup;
                                            d.geom_editor.node_edit = false;
                                            d.geom_editor.pick_mode =
                                                if picking_this { GeomPickMode::None } else { pick_for_kind };
                                            *jump_to_stage = Some(GeomEditorStage::MeshingInterfaces);
                                        }
                                    });
                                }
                                ui.indent(("omp_add_iface_btn", aid), |ui| {
                                    if ui.small_button("+ Add interface").clicked()
                                        && let Some(g) = d.project.geometry_mut(aid)
                                    {
                                        let mut n = g.interfaces.len() + 1;
                                        while g.interfaces.iter().any(|i| i.name == format!("iface_{n}")) {
                                            n += 1;
                                        }
                                        let name = format!("iface_{n}");
                                        let (ekind, pmode) = match g.dim {
                                            GeomDim::D1 => (GeomEntityKind::Point, GeomPickMode::PickPoint),
                                            GeomDim::D2 => (GeomEntityKind::Line, GeomPickMode::PickEdge),
                                            GeomDim::D3 => (GeomEntityKind::Face, GeomPickMode::PickFace),
                                        };
                                        g.interfaces.push(GeomInterfaceDef {
                                            name: name.clone(),
                                            entity_kind: ekind,
                                            selectors: Vec::new(),
                                            surface_only: true,
                                            frame_axis: None,
                                            default_domain: None,
                                        });
                                        d.geom_editor.selected_iface = Some(name);
                                        d.geom_editor.step = GeomStep::Setup;
                                        d.geom_editor.pick_mode = pmode;
                                        *jump_to_stage = Some(GeomEditorStage::MeshingInterfaces);
                                        out.changed = true;
                                        out.discrete_commit = true;
                                    }
                                });
                            }

                            // ---- 8. Mesh (status + quick Generate mesh) ----
                            let mesh_status = if d.geom_editor.mesh_job.is_some() {
                                "Meshing…".to_string()
                            } else if let Some(q) = d.geom_editor.last_quality.as_ref() {
                                format!("{}n · {}e", q.n_nodes, q.n_elems)
                            } else if d.geom_editor.mesh_failed.is_some() {
                                "Failed".to_string()
                            } else if d.project.geometry(aid).is_some_and(|g| g.mesh_spec.as_ref().is_some_and(|s| s.enabled)) {
                                "Ready".to_string()
                            } else {
                                "Off".to_string()
                            };
                            let m_hdr = sc_tree_row(
                                ui,
                                egui::Id::unique(("omp_tree_mesh", aid)),
                                &ScTreeRow {
                                    depth: 0,
                                    fold: Some(d.geom_editor.solidcraft.fold_mesh),
                                    icon: "table",
                                    label: "Mesh",
                                    secondary: &mesh_status,
                                    selected: d.geom_editor.stage == GeomEditorStage::MeshingInterfaces
                                        && d.geom_editor.step == GeomStep::Meshing,
                                    ..Default::default()
                                },
                            );
                            if m_hdr.fold {
                                d.geom_editor.solidcraft.fold_mesh = !d.geom_editor.solidcraft.fold_mesh;
                            } else if m_hdr.clicked {
                                d.geom_editor.solidcraft.fold_mesh = !d.geom_editor.solidcraft.fold_mesh;
                                d.geom_editor.step = GeomStep::Meshing;
                                d.geom_editor.pick_mode = GeomPickMode::None;
                                *jump_to_stage = Some(GeomEditorStage::MeshingInterfaces);
                            }
                            if d.geom_editor.solidcraft.fold_mesh {
                                ui.indent(("omp_tree_mesh_ind", aid), |ui| {
                                    if let Some(q) = d.geom_editor.last_quality.as_ref() {
                                        ui.label(
                                            RichText::new(format!(
                                                "{} nodes · {} elems · min J {:.3}",
                                                q.n_nodes, q.n_elems, q.min_jacobian
                                            ))
                                            .small()
                                            .color(t.text_dim),
                                        );
                                    }
                                    ui.horizontal_wrapped(|ui| {
                                        if ui.small_button("Generate mesh").clicked() {
                                            if let Some(g) = d.project.geometry_mut(aid) {
                                                let sp = g.mesh_spec.get_or_insert_with(|| default_mesh_spec(g.dim));
                                                sp.enabled = true;
                                                out.changed = true;
                                                out.discrete_commit = true;
                                            }
                                            d.geom_editor.step = GeomStep::Meshing;
                                            d.geom_editor.pick_mode = GeomPickMode::None;
                                            d.geom_editor.last_mesh_key.clear();
                                            d.geom_editor.mesh_failed = None;
                                            d.geom_editor.mesh_now = true;
                                            *jump_to_stage = Some(GeomEditorStage::MeshingInterfaces);
                                        }
                                        if ui.small_button("Settings…").clicked() {
                                            d.geom_editor.step = GeomStep::Meshing;
                                            d.geom_editor.pick_mode = GeomPickMode::None;
                                            *jump_to_stage = Some(GeomEditorStage::MeshingInterfaces);
                                        }
                                    });
                                });
                            }
                        }

                        // ---- 9. Parameters & OMP Material summary ----
                        let params = d.geom_editor.solidcraft.host.parameters();
                        let density = d.geom_editor.solidcraft.resolve_density(&d.project);
                        let pm_hdr = sc_tree_row(
                            ui,
                            egui::Id::unique("sc_tree_params_mat"),
                            &ScTreeRow {
                                depth: 0,
                                fold: Some(d.geom_editor.solidcraft.fold_params_mat),
                                icon: "material",
                                label: "Parameters & material",
                                ..Default::default()
                            },
                        );
                        if pm_hdr.fold || pm_hdr.clicked {
                            d.geom_editor.solidcraft.fold_params_mat = !d.geom_editor.solidcraft.fold_params_mat;
                        }
                        if d.geom_editor.solidcraft.fold_params_mat {
                            let mat_id = d.geom_editor.solidcraft.material_id.clone();
                            let app = materials::resolve_appearance(&d.project.materials, &mat_id);
                            let swatch = Color32::from_rgb(app.color[0], app.color[1], app.color[2]);
                            let mat_label = d
                                .project
                                .material(&mat_id)
                                .map(|m| m.name.clone())
                                .or_else(|| materials::find_builtin_material(&mat_id).map(|m| m.name))
                                .unwrap_or(mat_id);
                            let rho_str = format!("{density:.0} kg/m³");
                            let mat_r = sc_tree_row(
                                ui,
                                egui::Id::unique("sc_tree_mat_row"),
                                &ScTreeRow {
                                    depth: 1,
                                    icon: "material",
                                    label: &mat_label,
                                    name: true,
                                    swatch: Some(swatch),
                                    secondary: &rho_str,
                                    ..Default::default()
                                },
                            );
                            if mat_r.clicked {
                                *jump_to_stage = Some(GeomEditorStage::SketchCad);
                                pending_cmds.push("material.assign".into());
                            }
                            let p_cnt = format!("{} param(s)", params.len());
                            let par_r = sc_tree_row(
                                ui,
                                egui::Id::unique("sc_tree_params_row"),
                                &ScTreeRow {
                                    depth: 1,
                                    icon: "params",
                                    label: "Parameters",
                                    secondary: &p_cnt,
                                    ..Default::default()
                                },
                            );
                            if par_r.clicked {
                                *jump_to_stage = Some(GeomEditorStage::SketchCad);
                                pending_cmds.push("parameters.change".into());
                            }
                        }

                        if !d.geom_editor.solidcraft.prep_log.is_empty() {
                            ui.separator();
                            ui.label(
                                RichText::new(&d.geom_editor.solidcraft.prep_log)
                                    .small()
                                    .color(theme::accent(dark)),
                            );
                        }
                    });
            });
        });

    // Apply deferred switcher / asset actions cleanly outside the Area closure
    if toggle_model_preview_overlay {
        d.geom_editor.show_model_preview = !d.geom_editor.show_model_preview;
        if d.geom_editor.show_model_preview {
            d.ensure_preview();
        }
    }
    if let Some(gid) = pick_asset {
        d.geom_editor.view_target = GeomViewTarget::Asset;
        d.geom_editor.selected_asset = Some(gid);
        d.geom_editor.reset_for_asset_switch();
        if let Some(gname) = d.project.geometry(gid).map(|g| g.name.clone()) {
            let Doc { project, geom_editor, .. } = d;
            switch_to_asset_part(&mut geom_editor.solidcraft, project, &gname, Some(gid), out);
            geom_editor.solidcraft.set_status(format!("Selected geometry '{gname}'"), false);
        }
        d.geom_editor.view3d.fitted = false;
        d.geom_editor.view2d.fitted = false;
        d.geom_editor.fit_requested = true;
    }
    if let Some(ai) = pick_asm {
        d.geom_editor.view_target = GeomViewTarget::Assembly;
        d.geom_editor.cad.selected_asm = ai;
        let asm_info = d.project.assemblies.get(ai).map(|asm| (asm.name.clone(), eval_assembly_solids(asm)));
        if let Some((aname, solids)) = asm_info {
            d.geom_editor.cad.asm_eval_cache = solids;
            d.geom_editor.cad.asm_mesh_cache = None;
            d.geom_editor.cad.interference.clear();
            d.geom_editor.cad.mate_report = None;
            let Doc { project, geom_editor, .. } = d;
            switch_to_asset_part(&mut geom_editor.solidcraft, project, &aname, None, out);
            geom_editor.solidcraft.set_status(format!("Selected assembly '{aname}'"), false);
        }
        d.geom_editor.view3d.fitted = false;
        d.geom_editor.fit_requested = true;
    }
    if pick_model_preview {
        d.geom_editor.view_target = GeomViewTarget::ModelPreview;
        d.ensure_preview();
        d.geom_editor.view3d.fitted = false;
        d.geom_editor.fit_requested = true;
    }
    if let Some(aid) = dup_asset
        && let Some(mut copy) = d.project.geometry(aid).cloned()
    {
        copy.name = d.project.unique_geometry_name(&format!("{} Copy", copy.name));
        let cname = copy.name.clone();
        let new_id = d.project.add_geometry(copy);
        d.geom_editor.selected_asset = Some(new_id);
        d.geom_editor.view_target = GeomViewTarget::Asset;
        d.geom_editor.reset_for_asset_switch();
        let Doc { project, geom_editor, .. } = d;
        switch_to_asset_part(&mut geom_editor.solidcraft, project, &cname, Some(new_id), out);
        out.changed = true;
        out.discrete_commit = true;
    }
    if let Some(aid) = req_delete_asset {
        let name = d.project.geometry(aid).map(|g| g.name.clone()).unwrap_or_else(|| format!("Geometry-{aid}"));
        let usage = d.project.geometry_usage(aid);
        d.geom_editor.pending_delete = Some(PendingDeleteModal { asset_id: aid, name, usage });
    }
    if let Some(cmd) = quick_cmd {
        pending_cmds.push(cmd.to_string());
    }
}

/// The right-click menu of a timeline step (or model-tree feature row), clamped inside viewport bounds
/// and anchored above the 36 px bottom timeline bar when opened near the bottom.
fn show_timeline_menu(ctx: &egui::Context, sc: &mut SolidCraftWorkspace) {
    let Some((id, pos)) = sc.ribbon.timeline_menu else {
        sc.menu_seen = false;
        sc.menu_target = None;
        return;
    };
    // a right-click on another step reopens the menu there: its click must not close it
    if sc.menu_target != Some((id, pos)) {
        sc.menu_target = Some((id, pos));
        sc.menu_seen = false;
    }
    let Some(f) = sc.host.features().into_iter().find(|f| f.id == id) else {
        sc.ribbon.timeline_menu = None;
        return;
    };
    let screen = ctx.content_rect();
    let est_w = 172.0;
    let est_h = 152.0;
    let max_y = (screen.bottom() - 40.0 - est_h).max(screen.top() + 8.0);
    let clamped_pos = pos2(
        pos.x.clamp(screen.left() + 8.0, (screen.right() - est_w - 8.0).max(screen.left() + 8.0)),
        pos.y.clamp(screen.top() + 8.0, max_y),
    );
    let mut close = false;
    let area = egui::Area::new(egui::Id::unique("sc_timeline_menu"))
        .order(egui::Order::Foreground)
        .fixed_pos(clamped_pos)
        .show(ctx, |ui| {
            egui::Frame::popup(ui.style()).show(ui, |ui| {
                ui.set_min_width(150.0);
                ui.label(RichText::new(&f.name).strong().small());
                ui.separator();
                if ui.button("Edit feature").clicked() {
                    sc.begin_edit(id);
                    close = true;
                }
                let idx = f.index;
                if ui.button("Roll timeline here").clicked() {
                    match sc.host.rollback_to(Some(idx + 1)) {
                        Ok(_) => sc.refresh_cache(),
                        Err(e) => sc.set_status(e, true),
                    }
                    close = true;
                }
                let label = if f.suppressed { "Unsuppress" } else { "Suppress" };
                if ui.button(label).clicked() {
                    sc.run(
                        "timeline.suppress",
                        json!({ "feature": id, "suppressed": !f.suppressed }),
                        format!("{label}ed '{}'", f.name),
                    );
                    close = true;
                }
                if ui.button("Delete").clicked() {
                    if sc.run("timeline.delete", json!({ "feature": id }), format!("Deleted feature '{}'", f.name)) {
                        sc.ribbon.selected_feature = None;
                        if sc.edit_feature == Some(id) {
                            sc.edit_feature = None;
                        }
                    }
                    close = true;
                }
            });
        });
    if sc.menu_seen && (close || area.response.clicked_elsewhere()) {
        sc.ribbon.timeline_menu = None;
        sc.menu_seen = false;
    } else if close {
        sc.ribbon.timeline_menu = None;
        sc.menu_seen = false;
    } else {
        sc.menu_seen = true;
    }
}

/// Edit contents of the selected timeline feature: rename, edit parameters via schema-driven [`CmdForm`],
/// plus an optional collapsible raw key/value + JSON inspector.
fn draw_edit_feature_contents(
    ui: &mut egui::Ui,
    sc: &mut SolidCraftWorkspace,
    f: &solidcraft_embed::FeatureSummary,
    _dark: bool,
) {
    let id = f.id;
    ui.horizontal(|ui| {
        ui.label("Name");
        ui.add(egui::TextEdit::singleline(&mut sc.edit_rename).desired_width(140.0));
        if ui.small_button("Rename").clicked() {
            let nm = sc.edit_rename.trim().to_string();
            if sc.run("timeline.rename", json!({ "feature": id, "name": nm }), format!("Renamed to '{nm}'")) {
                sc.refresh_edit_info();
            }
        }
    });
    ui.add_space(4.0);

    // Schema-driven parameter form derived from `timeline.inspect`'s `definition`
    let bodies: Vec<String> = sc.cached_bodies.iter().map(|b| b.name.clone()).collect();
    let feats = sc.host.features();
    let features: Vec<String> = feats.iter().map(|x| x.name.clone()).collect();
    let sketches: Vec<String> = feats.iter().filter(|x| x.kind.contains("Sketch")).map(|x| x.name.clone()).collect();
    let selected = sc.cached_bodies.get(sc.selected_body).map(|b| b.name.clone());
    let ctx = FormCtx { bodies: &bodies, features: &features, sketches: &sketches, selected_body: selected.as_deref() };

    if sc.edit_form.schema.is_some() {
        sc.edit_form.show(ui, &ctx);
        ui.horizontal_wrapped(|ui| {
            if ui.button("Apply Changes").clicked() {
                let set = sc.edit_form.params();
                if sc.run("timeline.edit", json!({ "feature": id, "set": set }), format!("Updated '{}'", f.name)) {
                    sc.refresh_edit_info();
                }
            }
            if ui.small_button("Reload").clicked() {
                sc.refresh_edit_info();
            }
        });
    } else {
        ui.label(RichText::new("No editable schema fields reported for this feature.").small().weak());
    }

    ui.separator();
    ui.horizontal_wrapped(|ui| {
        let label = if f.suppressed { "Unsuppress" } else { "Suppress" };
        if ui.small_button(label).clicked() {
            sc.run(
                "timeline.suppress",
                json!({ "feature": id, "suppressed": !f.suppressed }),
                format!("{label}ed '{}'", f.name),
            );
        }
        if ui.small_button("Delete").clicked()
            && sc.run("timeline.delete", json!({ "feature": id }), format!("Deleted '{}'", f.name))
        {
            sc.edit_feature = None;
            sc.ribbon.selected_feature = None;
        }
    });

    egui::CollapsingHeader::new(RichText::new("Advanced (raw field / JSON)").small())
        .id_salt("sc_edit_info")
        .default_open(false)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Set");
                ui.add(egui::TextEdit::singleline(&mut sc.edit_key).hint_text("extent.distance").desired_width(110.0));
                ui.add(egui::TextEdit::singleline(&mut sc.edit_val).hint_text("value").desired_width(60.0));
                if ui.small_button("Apply").clicked() && !sc.edit_key.trim().is_empty() {
                    let v: Value = serde_json::from_str(sc.edit_val.trim())
                        .unwrap_or_else(|_| Value::String(sc.edit_val.trim().to_string()));
                    let key = sc.edit_key.trim().to_string();
                    let mut set = serde_json::Map::new();
                    set.insert(key.clone(), v);
                    if sc.run(
                        "timeline.edit",
                        json!({ "feature": id, "set": Value::Object(set) }),
                        format!("Set {key} on '{}'", f.name),
                    ) {
                        sc.refresh_edit_info();
                    }
                }
            });
            egui::ScrollArea::vertical().max_height(160.0).id_salt("sc_edit_info_scroll").show(ui, |ui| {
                ui.label(RichText::new(&sc.edit_info).monospace().small());
            });
        });
}

fn dispatch_action(
    act: SolidCraftAction,
    sc: &mut SolidCraftWorkspace,
    project: &mut Project,
    view3d: &mut View3D,
    out: &mut EditorOut,
    jump_to_stage: &mut Option<GeomEditorStage>,
) {
    match act {
        SolidCraftAction::View(vs) => {
            SolidCraftWorkspace::apply_view_shortcut(view3d, sc.bounds, vs);
        }
        SolidCraftAction::TogglePalette | SolidCraftAction::SelectTab(_) => {}
        SolidCraftAction::FeatureSelect(id) => {
            sc.ribbon.selected_feature = Some(id);
        }
        SolidCraftAction::FeatureEdit(id) => sc.begin_edit(id),
        SolidCraftAction::FeatureReorder { id, slot } => {
            let feats = sc.host.features();
            if let Some(from) = feats.iter().position(|f| f.id == id) {
                let pos = reorder_position(from, slot, feats.len());
                if pos != from {
                    sc.run("timeline.reorder", json!({ "feature": id, "position": pos }), "Reordered timeline feature");
                }
            }
        }
        SolidCraftAction::TimelineRoll(idx) => match sc.host.rollback_to(idx) {
            Ok(_) => {
                sc.refresh_cache();
                sc.set_status(format!("Timeline marker set to {:?}", idx), false);
            }
            Err(e) => sc.set_status(e, true),
        },
        SolidCraftAction::TimelineStepBack => {
            let cur = sc.host.session.doc.marker.unwrap_or(sc.host.features().len());
            if cur > 0 {
                match sc.host.rollback_to(Some(cur - 1)) {
                    Ok(_) => sc.refresh_cache(),
                    Err(e) => sc.set_status(e, true),
                }
            }
        }
        SolidCraftAction::TimelineStepForward => {
            let n = sc.host.features().len();
            let cur = sc.host.session.doc.marker.unwrap_or(n);
            if cur < n {
                let next = if cur + 1 >= n { None } else { Some(cur + 1) };
                match sc.host.rollback_to(next) {
                    Ok(_) => sc.refresh_cache(),
                    Err(e) => sc.set_status(e, true),
                }
            }
        }
        SolidCraftAction::Command(cmd) => match cmd.as_str() {
            "edit.undo" => match sc.host.undo() {
                Ok(_) => {
                    sc.refresh_cache();
                    sc.set_status("Undo", false);
                }
                Err(e) => sc.set_status(e, true),
            },
            "edit.redo" => match sc.host.redo() {
                Ok(_) => {
                    sc.refresh_cache();
                    sc.set_status("Redo", false);
                }
                Err(e) => sc.set_status(e, true),
            },
            "sketch.create" => match sc.host.execute("sketch.create", json!({ "plane": sc.sketch_plane })) {
                Ok(_) => {
                    sc.ribbon.active_tab = "SKETCH".to_string();
                    sc.ribbon.active_tool = Some("sketch.rect".to_string());
                    sc.set_status(
                        format!(
                            "Started sketch on {} plane (L Line · R Rect · C Circle · Esc Finish)",
                            sc.sketch_plane.to_uppercase()
                        ),
                        false,
                    );
                }
                Err(e) => sc.set_status(e, true),
            },
            "sketch.create3d" => match sc.host.execute("sketch.create3d", json!({})) {
                Ok(_) => {
                    sc.ribbon.active_tab = "SKETCH".to_string();
                    sc.ribbon.active_tool = Some("sketch.line3d".to_string());
                    sc.set_status("Started 3D sketch", false);
                }
                Err(e) => sc.set_status(e, true),
            },
            "sketch.finish" | "sketch.finish_auto_constrain" => match sc.host.execute(cmd.as_str(), json!({})) {
                Ok(_) => {
                    sc.ribbon.active_tab = sc.ribbon.return_tab.clone();
                    sc.ribbon.active_tool = None;
                    sc.refresh_cache();
                    sc.set_status("Finished sketch", false);
                }
                Err(e) => sc.set_status(e, true),
            },
            // VIEW / SELECT selection filter toggles
            c if c.starts_with("select.filter.") => {
                if let Some((lbl, on)) = sc.ribbon.select_filters.toggle(c) {
                    sc.set_status(format!("Selection filter: {lbl} {}", if on { "ON" } else { "OFF" }), false);
                }
            }
            // MANAGE / MATERIALS (strictly OMP materials library)
            "material.assign" | "omp.assign_material" => {
                sc.ribbon.active_tool = Some("material.assign".to_string());
                sc.inspector_tab = 0;
                sc.set_status("Select an OMP material to assign to the CAD part", false);
            }
            "appearance.assign" => {
                sc.ribbon.active_tool = Some("appearance.assign".to_string());
                sc.inspector_tab = 0;
                sc.set_status("Edit OMP material visual appearance (color, metallic, roughness, opacity)", false);
            }
            "material.properties.validate" => {
                let report = validate_omp_material(project, &sc.material_id);
                let ok = !report.starts_with("Issue");
                sc.material_validation_log = report.clone();
                sc.ribbon.active_tool = Some("material.properties.validate".to_string());
                sc.inspector_tab = 0;
                sc.set_status(report, !ok);
            }
            "library.inspect" => {
                sc.ribbon.active_tool = Some("library.inspect".to_string());
                sc.inspector_tab = 0;
                sc.set_status("Inspecting OMP materials library", false);
            }
            "library.export" => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("OMP Material Library JSON", &["json"])
                    .set_file_name("omp_materials.json")
                    .save_file()
                {
                    // library file (materials and the tables they refer to), as the Materials editor imports it
                    let (all_mats, tables): (Vec<_>, Vec<_>) = if project.materials.is_empty() {
                        let lib = materials::library_materials();
                        (lib.to_vec(), lib.tables())
                    } else {
                        (project.materials.clone(), project.tables.clone())
                    };
                    let txt = materials::export_library_json(&all_mats, &tables, false);
                    match std::fs::write(&path, txt).map_err(|e| e.to_string()) {
                        Ok(()) => sc.set_status(
                            format!("Exported {} OMP material(s) to {}", all_mats.len(), path.display()),
                            false,
                        ),
                        Err(e) => sc.set_status(format!("Material library export failed: {e}"), true),
                    }
                }
            }
            "library.apply" => {
                let idx = store_assembly(sc, project, false);
                for part in &mut project.assemblies[idx].parts {
                    part.material_id = Some(sc.material_id.clone());
                }
                // a material of an installed package comes with its tables
                materials::adopt_package_material(&mut project.materials, &mut project.tables, &sc.material_id);
                out.changed = true;
                out.discrete_commit = true;
                sc.set_status(
                    format!("Applied OMP material '{}' to assembly '{}'", sc.material_id, sc.part_name),
                    false,
                );
            }
            // MANAGE / PARAMETERS
            "parameters.change" => {
                sc.ribbon.active_tool = Some("parameters.change".to_string());
            }
            "parameters.graph" => {
                sc.ribbon.active_tool = Some("parameters.graph".to_string());
            }
            "parameters.import" => {
                if let Some(path) = rfd::FileDialog::new().add_filter("Parameters JSON", &["json"]).pick_file() {
                    match std::fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|s| {
                        serde_json::from_str::<Vec<solidcraft_embed::ParamSummary>>(&s).map_err(|e| e.to_string())
                    }) {
                        Ok(list) => {
                            let mut n = 0usize;
                            for p in list {
                                let res = sc
                                    .host
                                    .set_parameter(&p.name, &p.expression)
                                    .or_else(|_| sc.host.add_parameter(&p.name, &p.expression, &p.unit, &p.comment));
                                if res.is_ok() {
                                    sc.param_edits.insert(p.name, p.expression);
                                    n += 1;
                                }
                            }
                            sc.refresh_cache();
                            sc.set_status(format!("Imported {n} parameter(s) from {}", path.display()), false);
                        }
                        Err(e) => sc.set_status(format!("Parameter import failed: {e}"), true),
                    }
                }
            }
            "parameters.export" => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Parameters JSON", &["json"])
                    .set_file_name("parameters.json")
                    .save_file()
                {
                    let params = sc.host.parameters();
                    match serde_json::to_string_pretty(&params)
                        .map_err(|e| e.to_string())
                        .and_then(|txt| std::fs::write(&path, txt).map_err(|e| e.to_string()))
                    {
                        Ok(()) => sc
                            .set_status(format!("Exported {} parameter(s) to {}", params.len(), path.display()), false),
                        Err(e) => sc.set_status(format!("Parameter export failed: {e}"), true),
                    }
                }
            }
            // MANAGE / CONFIGURATIONS
            "config.table" | "config.configure" | "config.rules" | "config.preview" => {
                sc.ribbon.active_tool = Some(cmd);
            }
            // VIEW / VIEWS
            "view.apply" | "view.save" | "view.rename" | "view.delete" | "view.list" | "view.navigate" => {
                if cmd == "view.save" {
                    let next_n = sc.saved_views.len() + 1;
                    sc.new_view_name = format!("View {next_n}");
                }
                sc.ribbon.active_tool = Some("view.list".to_string());
            }
            // Parameterless CAD engine commands dispatched directly
            "component.capture_position"
            | "component.revert_position"
            | "contact.enable_all"
            | "contact.disable_all"
            | "timeline.compute_all" => {
                sc.run(cmd.as_str(), json!({}), format!("Ran {cmd}"));
            }
            // INSPECT / MEASURE extras
            "inspect.center_of_mass" | "component.properties" => {
                let rho = sc.resolve_density(project);
                let mut tot_v = 0.0;
                let mut tot_a = 0.0;
                let mut com = [0.0; 3];
                for b in &sc.cached_bodies {
                    if sc.hidden_bodies.contains(&b.name) {
                        continue;
                    }
                    tot_v += b.volume_m3;
                    tot_a += b.area_m2;
                    for k in 0..3 {
                        com[k] += b.centroid_m[k] * b.volume_m3;
                    }
                }
                if tot_v > 0.0 {
                    for k in 0..3 {
                        com[k] /= tot_v;
                    }
                }
                sc.set_status(
                    format!(
                        "Properties ({}): m={:.4} kg (@ {:.0} kg/m³), V={:.4e} m³, A={:.4e} m², COM=[{:.4}, {:.4}, {:.4}] m",
                        sc.material_id,
                        tot_v * rho,
                        rho,
                        tot_v,
                        tot_a,
                        com[0],
                        com[1],
                        com[2]
                    ),
                    false,
                );
            }
            "omp.expose_casesetup" => {
                let n = solidcraft_bridge::expose_solidcraft_params_to_project(&sc.host, project);
                out.changed = true;
                out.discrete_commit = true;
                sc.set_status(format!("Exposed {n} CAD parameter(s) to Project CaseSetup"), false);
            }
            "omp.push_asset" => {
                if let Some(b) = sc.cached_bodies.get(sc.selected_body).cloned() {
                    let asset = solidcraft_bridge::body_to_geometry_asset(&b, Some(&sc.material_id));
                    let next_id = project.add_geometry(asset);
                    out.changed = true;
                    out.discrete_commit = true;
                    *jump_to_stage = Some(GeomEditorStage::MeshingInterfaces);
                    sc.set_status(format!("Pushed '{}' into GeometryAsset #{next_id}", b.name), false);
                } else {
                    sc.set_status("No evaluated CAD body to push", true);
                }
            }
            "omp.open_meshing" => {
                *jump_to_stage = Some(GeomEditorStage::MeshingInterfaces);
            }
            "omp.migrate_mates" => {
                let idx = store_assembly(sc, project, false);
                let rep = omp_cad::migrate_joints(&project.assemblies[idx]);
                out.changed = true;
                out.discrete_commit = true;
                sc.set_status(
                    format!(
                        "Mate Migration: {} joint(s), Grübler DOF M = {} ({} suggestion(s))",
                        rep.mappings.len(),
                        rep.grubler_dof,
                        rep.suggestions.len()
                    ),
                    false,
                );
                *jump_to_stage = Some(GeomEditorStage::AssemblyMaterials);
            }
            "omp.convert_to_model" => {
                // replaces the project's components, connections, geometries, materials and cases: ask first
                sc.confirm_convert = true;
            }
            "omp.import_asm" => import_assembly_file(sc, project, out, jump_to_stage),
            "omp.prep_defeature" => {
                if let Some(b) = sc.cached_bodies.get(sc.selected_body) {
                    let solid = solidcraft_bridge::body_to_evaluated_solid(b);
                    let (_clean, rep) =
                        omp_cad::defeature_solid(&solid, sc.defeature_min_area, sc.defeature_max_fillet_r, 10.0);
                    sc.prep_log = format!(
                        "Defeature '{}': {} small faces, {} fillets, {} slivers removed (watertight={})",
                        b.name,
                        rep.removed_small_faces,
                        rep.removed_fillet_faces,
                        rep.removed_sliver_tris,
                        rep.heal.is_watertight
                    );
                    sc.set_status(sc.prep_log.clone(), false);
                }
            }
            "omp.prep_midsurface" => {
                if let Some(b) = sc.cached_bodies.get(sc.selected_body) {
                    let solid = solidcraft_bridge::body_to_evaluated_solid(b);
                    match omp_cad::extract_midsurface(&solid, sc.midsurface_max_t) {
                        Ok(ms) => {
                            sc.prep_log = format!(
                                "Midsurface '{}': {} pairs, {} shell tris, mean t={:.4} m",
                                b.name,
                                ms.pair_count,
                                ms.tris.len(),
                                ms.mean_thickness
                            );
                            sc.set_status(sc.prep_log.clone(), false);
                        }
                        Err(e) => sc.set_status(format!("Midsurface: {e}"), true),
                    }
                }
            }
            "omp.prep_beam" => {
                if let Some(b) = sc.cached_bodies.get(sc.selected_body) {
                    let solid = solidcraft_bridge::body_to_evaluated_solid(b);
                    match omp_cad::extract_beam_centerline(&solid) {
                        Ok(bm) => {
                            sc.prep_log = format!(
                                "Beam '{}': L={:.4} m, A={:.3e} m², Iyy={:.3e}, Izz={:.3e}",
                                b.name, bm.length, bm.area, bm.i_yy, bm.i_zz
                            );
                            sc.set_status(sc.prep_log.clone(), false);
                        }
                        Err(e) => sc.set_status(format!("Beam extract: {e}"), true),
                    }
                }
            }
            "omp.prep_fluid" => {
                if let Some(b) = sc.cached_bodies.get(sc.selected_body) {
                    let solid = solidcraft_bridge::body_to_evaluated_solid(b);
                    match omp_cad::extract_fluid_volume(
                        &solid,
                        omp_cad::FluidVolumeMode::Enclosure { pad_neg: sc.enclosure_pad, pad_pos: sc.enclosure_pad },
                    ) {
                        Ok(fv) => {
                            sc.prep_log = format!(
                                "Fluid Volume '{}': {} fluid tris (pad {:?} m)",
                                b.name,
                                fv.tris.len(),
                                sc.enclosure_pad
                            );
                            sc.set_status(sc.prep_log.clone(), false);
                        }
                        Err(e) => sc.set_status(format!("Fluid Volume: {e}"), true),
                    }
                }
            }
            "file.insert_step" => {
                if let Some(path) = rfd::FileDialog::new().add_filter("STEP CAD", &["step", "stp"]).pick_file() {
                    let pstr = path.to_string_lossy().to_string();
                    match sc.host.import_step(&pstr) {
                        Ok(_) => {
                            sc.refresh_cache();
                            sc.set_status(format!("Imported STEP: {}", path.display()), false);
                        }
                        Err(e) => sc.set_status(format!("STEP import failed: {e}"), true),
                    }
                }
            }
            "file.insert_mesh" => {
                if let Some(path) = rfd::FileDialog::new().add_filter("Mesh", &["stl", "obj", "3mf"]).pick_file() {
                    let pstr = path.to_string_lossy().to_string();
                    sc.run("file.insert_mesh", json!({ "path": pstr }), format!("Inserted mesh: {}", path.display()));
                }
            }
            "file.save_mesh" => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Mesh (STL / OBJ / 3MF)", &["stl", "obj", "3mf"])
                    .set_file_name("part.stl")
                    .save_file()
                {
                    let pstr = path.to_string_lossy().to_string();
                    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("stl").to_ascii_lowercase();
                    let res = match ext.as_str() {
                        "obj" => sc.host.export_obj(&pstr),
                        "3mf" => sc.host.export_3mf(&pstr),
                        _ => sc.host.export_stl(&pstr),
                    };
                    match res {
                        Ok(_) => sc.set_status(format!("Saved mesh: {}", path.display()), false),
                        Err(e) => sc.set_status(format!("Save mesh failed: {e}"), true),
                    }
                }
            }
            "sketch.insert_dxf" => {
                if let Some(path) = rfd::FileDialog::new().add_filter("DXF", &["dxf"]).pick_file() {
                    let pstr = path.to_string_lossy().to_string();
                    sc.run("sketch.insert_dxf", json!({ "path": pstr }), format!("Inserted DXF: {}", path.display()));
                }
            }
            "sketch.insert_svg" => {
                if let Some(path) = rfd::FileDialog::new().add_filter("SVG", &["svg"]).pick_file() {
                    let pstr = path.to_string_lossy().to_string();
                    sc.run("sketch.insert_svg", json!({ "path": pstr }), format!("Inserted SVG: {}", path.display()));
                }
            }
            "file.export_step" => {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("STEP CAD", &["step", "stp"])
                    .set_file_name("model.step")
                    .save_file()
                {
                    let pstr = path.to_string_lossy().to_string();
                    match sc.host.export_step(&pstr) {
                        Ok(_) => sc.set_status(format!("Exported STEP: {}", path.display()), false),
                        Err(e) => sc.set_status(format!("STEP export failed: {e}"), true),
                    }
                }
            }
            "file.export_urdf" => {
                if let Some(path) =
                    rfd::FileDialog::new().add_filter("URDF", &["urdf"]).set_file_name("assembly.urdf").save_file()
                {
                    let pstr = path.to_string_lossy().to_string();
                    match sc.host.export_urdf(&pstr) {
                        Ok(_) => sc.set_status(format!("Exported URDF: {}", path.display()), false),
                        Err(e) => sc.set_status(format!("URDF export failed: {e}"), true),
                    }
                }
            }
            "inspect.measure" => {
                if let Some(b) = sc.cached_bodies.get(sc.selected_body) {
                    let rho = sc.resolve_density(project);
                    sc.set_status(
                        format!(
                            "Measure '{}': V={:.4e} m³, A={:.4e} m², m={:.4} kg, {} faces, {} edges",
                            b.name,
                            b.volume_m3,
                            b.area_m2,
                            b.volume_m3 * rho,
                            b.faces_count,
                            b.edges_count
                        ),
                        false,
                    );
                }
            }
            "component.create" => match sc.host.execute("component.create", json!({})) {
                Ok(_) => sc.set_status("Created new CAD component", false),
                Err(e) => sc.set_status(e, true),
            },
            "component.from_bodies" => match sc.host.execute("component.from_bodies", json!({})) {
                Ok(_) => sc.set_status("Converted bodies to CAD components", false),
                Err(e) => sc.set_status(e, true),
            },
            "timeline.delete" => {
                // only a step the user selected; never a guess such as the last feature
                let target =
                    sc.ribbon.selected_feature.and_then(|id| sc.host.features().into_iter().find(|f| f.id == id));
                if let Some(f) = target {
                    if sc.run("timeline.delete", json!({ "feature": f.id }), format!("Deleted feature '{}'", f.name)) {
                        sc.ribbon.selected_feature = None;
                        if sc.edit_feature == Some(f.id) {
                            sc.edit_feature = None;
                        }
                    }
                }
            }
            other => {
                // If a 2D sketch tool is invoked outside an active sketch, open a sketch first.
                if other.starts_with("sketch.")
                    && !other.ends_with("3d")
                    && !matches!(other, "sketch.edit")
                    && sc.host.active_sketch().is_none()
                {
                    let _ = sc.host.execute("sketch.create", json!({ "plane": sc.sketch_plane }));
                    sc.ribbon.active_tab = "SKETCH".to_string();
                }
                let mapped = match other {
                    "sketch.rectangle.two_point" => "sketch.rect",
                    "sketch.circle.center" => "sketch.circle",
                    _ => other,
                };
                // Open the docked CAD inspector tool form
                sc.ribbon.active_tool = Some(mapped.to_string());
                sc.inspector_tab = 0;
            }
        },
    }
}

/// Validate the assigned OMP material's physical & appearance properties.
fn validate_omp_material(project: &Project, mat_id: &str) -> String {
    let mat = project.material(mat_id).or_else(|| materials::find_builtin_material(mat_id));
    let Some(m) = mat else {
        return format!("Issue: OMP material '{mat_id}' not found in project or material library");
    };
    // tables of a package material come from the library when the project does not have them yet
    let mut tables = project.tables.clone();
    materials::import_library_tables(&m, &mut tables);
    let res = m.resolve(&MaterialState::default(), &tables);
    let mut issues = Vec::new();
    if !(res.rho.is_finite() && res.rho > 0.0) {
        issues.push(format!("invalid density ρ={}", res.rho));
    }
    if !(res.youngs.is_finite() && res.youngs >= 0.0) {
        issues.push(format!("invalid Young's modulus E={}", res.youngs));
    }
    if !(res.poisson.is_finite() && res.poisson > -1.0 && res.poisson < 0.5) {
        issues.push(format!("Poisson's ratio ν={} out of (-1, 0.5)", res.poisson));
    }
    if !(res.k_th.is_finite() && res.k_th >= 0.0) {
        issues.push(format!("invalid thermal conductivity k={}", res.k_th));
    }
    if !(res.cp.is_finite() && res.cp > 0.0) {
        issues.push(format!("invalid specific heat cp={}", res.cp));
    }
    let app = m.effective_appearance();
    if !(0.0..=1.0).contains(&app.metallic)
        || !(0.0..=1.0).contains(&app.roughness)
        || !(0.0..=1.0).contains(&app.opacity)
    {
        issues.push("appearance metallic/roughness/opacity out of [0, 1]".to_string());
    }
    if issues.is_empty() {
        format!(
            "Valid '{}': ρ={:.1} kg/m³, E={:.3e} Pa, ν={:.3}, k={:.2} W/(m·K), cp={:.1} J/(kg·K)",
            m.name, res.rho, res.youngs, res.poisson, res.k_th, res.cp
        )
    } else {
        format!("Issue '{}': {}", m.name, issues.join("; "))
    }
}

fn draw_active_tool_form(
    ui: &mut egui::Ui,
    tool_id: &str,
    sc: &mut SolidCraftWorkspace,
    project: &mut Project,
    view3d: &mut View3D,
    out: &mut EditorOut,
    dark: bool,
) {
    match tool_id {
        "material.assign" | "library.inspect" => {
            let is_inspect = tool_id == "library.inspect";
            ui.label(
                RichText::new(if is_inspect {
                    "OMP Unified Materials Library (Project + Builtin)"
                } else {
                    "Assign OMP Material to CAD Part"
                })
                .strong(),
            );
            viewkit::search_box(
                ui,
                egui::Id::unique("sc_omp_mat_search"),
                &mut sc.material_filter,
                "Search OMP materials…",
                None,
            );
            let q = sc.material_filter.trim().to_ascii_lowercase();
            let rows = cached_material_rows(project, &mut sc.mat_cache_key, &mut sc.mat_cache);
            let mut picked: Option<(String, String)> = None;
            let border_col = theme::border_default(dark);

            egui::ScrollArea::vertical().max_height(260.0).id_salt("sc_omp_mat_list").show(ui, |ui| {
                for row in rows {
                    if !q.is_empty()
                        && !row.name.to_ascii_lowercase().contains(&q)
                        && !row.id.to_ascii_lowercase().contains(&q)
                    {
                        continue;
                    }
                    let selected = sc.material_id == row.id;
                    ui.horizontal(|ui| {
                        let (sr, _) = ui.allocate_exact_size(vec2(12.0, 12.0), egui::Sense::hover());
                        ui.painter().rect_filled(sr, 2.0, row.swatch);
                        ui.painter().rect_stroke(sr, 2.0, Stroke::new(1.0, border_col), egui::StrokeKind::Inside);
                        let tag = if row.is_project {
                            " [Project]".to_string()
                        } else {
                            row.package.as_ref().map(|p| format!(" [{p}]")).unwrap_or_default()
                        };
                        let lbl = format!("{}{tag} · {:.0} kg/m³", row.name, row.rho);
                        if ui.selectable_label(selected, lbl).clicked() && !is_inspect {
                            picked = Some((row.id.clone(), row.name.clone()));
                        }
                    });
                }
            });
            if let Some((mid, mname)) = picked {
                sc.material_id = mid;
                sc.set_status(format!("Assigned OMP material '{mname}'"), false);
            }
            ui.separator();
            ui.horizontal(|ui| {
                if ui.small_button("Edit Appearance…").clicked() {
                    sc.ribbon.active_tool = Some("appearance.assign".to_string());
                }
                if ui.small_button("Apply to Assembly").clicked() {
                    let idx = store_assembly(sc, project, false);
                    for part in &mut project.assemblies[idx].parts {
                        part.material_id = Some(sc.material_id.clone());
                    }
                    // a material of an installed package comes with its tables
                    materials::adopt_package_material(&mut project.materials, &mut project.tables, &sc.material_id);
                    out.changed = true;
                    out.discrete_commit = true;
                    sc.set_status(format!("Applied OMP material '{}' to assembly", sc.material_id), false);
                }
            });
        }
        "appearance.assign" => {
            let mat_id = sc.material_id.clone();
            let mut app = materials::resolve_appearance(&project.materials, &mat_id);
            let mat_name = project
                .material(&mat_id)
                .map(|m| m.name.clone())
                .or_else(|| materials::find_builtin_material(&mat_id).map(|m| m.name))
                .unwrap_or_else(|| mat_id.clone());
            ui.label(RichText::new(format!("OMP Appearance · {mat_name}")).strong());
            let mut changed = false;
            let mut rgba =
                [app.color[0], app.color[1], app.color[2], (app.opacity.clamp(0.0, 1.0) * 255.0).round() as u8];
            ui.horizontal(|ui| {
                ui.label("Base Color:");
                if ui.color_edit_button_srgba_unmultiplied(&mut rgba).changed() {
                    app.color = [rgba[0], rgba[1], rgba[2], 255];
                    app.opacity = (rgba[3] as f32 / 255.0).clamp(0.05, 1.0);
                    changed = true;
                }
                let sw = Color32::from_rgba_unmultiplied(
                    app.color[0],
                    app.color[1],
                    app.color[2],
                    (app.opacity * 255.0) as u8,
                );
                let (pr, _) = ui.allocate_exact_size(vec2(36.0, 18.0), egui::Sense::hover());
                ui.painter().rect_filled(pr, 4.0, sw);
                ui.painter().rect_stroke(
                    pr,
                    4.0,
                    Stroke::new(1.0, theme::border_default(dark)),
                    egui::StrokeKind::Inside,
                );
            });
            changed |= ui.add(egui::Slider::new(&mut app.metallic, 0.0..=1.0).text("Metallic")).changed();
            changed |= ui.add(egui::Slider::new(&mut app.roughness, 0.0..=1.0).text("Roughness")).changed();
            changed |= ui.add(egui::Slider::new(&mut app.opacity, 0.05..=1.0).text("Opacity")).changed();
            if ui.small_button("Reset to Default").clicked() {
                let cat = project
                    .material(&mat_id)
                    .map(|m| m.category)
                    .or_else(|| materials::find_builtin_material(&mat_id).map(|m| m.category))
                    .unwrap_or_default();
                app = materials::default_appearance_for(&mat_id, cat);
                changed = true;
            }
            if changed {
                // Promote builtin material into project.materials if not already present.
                if project.material(&mat_id).is_none()
                    && let Some(builtin) = materials::find_builtin_material(&mat_id)
                {
                    // (a material of an installed package brings the tables it refers to)
                    materials::adopt_library_material(&mut project.materials, &mut project.tables, &builtin);
                }
                if let Some(m) = project.materials.iter_mut().find(|m| m.id == mat_id) {
                    m.color = [app.color[0], app.color[1], app.color[2], (app.opacity * 255.0).round() as u8];
                    m.appearance = Some(MaterialAppearance {
                        color: app.color,
                        metallic: app.metallic,
                        roughness: app.roughness,
                        opacity: app.opacity,
                        // keep the optical fields and textures of the edited appearance
                        ..app.clone()
                    });
                    out.changed = true;
                    out.discrete_commit = true;
                }
            }
        }
        "material.properties.validate" => {
            ui.label(RichText::new(format!("OMP Material Validation · {}", sc.material_id)).strong());
            let ok = !sc.material_validation_log.starts_with("Issue");
            viewkit::status_banner(
                ui,
                if ok { viewkit::Severity::Success } else { viewkit::Severity::Error },
                &sc.material_validation_log,
            );
            if ui.small_button("Re-validate").clicked() {
                sc.material_validation_log = validate_omp_material(project, &sc.material_id);
            }
        }
        "parameters.change" => {
            let params = sc.host.parameters();
            ui.label(RichText::new(format!("Parameters ({})", params.len())).strong());
            let mut to_update: Option<(String, String)> = None;
            for p in &params {
                let buf = sc.param_edits.entry(p.name.clone()).or_insert_with(|| p.expression.clone());
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new(&p.name).monospace().strong());
                    let resp = ui.add(egui::TextEdit::singleline(buf).desired_width(96.0));
                    let si_text = match p.unit.as_str() {
                        "mm" | "cm" | "m" | "in" => format!("= {:.4} m", p.value_si),
                        "deg" | "rad" => format!("= {:.4} rad ({:.2}°)", p.value_si, p.value_si.to_degrees()),
                        "" | "1" | "-" => format!("= {:.4}", p.value_si),
                        u => format!("= {:.4} {u}", p.value_si),
                    };
                    ui.label(RichText::new(si_text).small().weak());
                    if (resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)))
                        || ui.small_button("Set").clicked()
                    {
                        to_update = Some((p.name.clone(), buf.clone()));
                    }
                });
            }
            if let Some((name, expr)) = to_update {
                match sc.host.set_parameter(&name, &expr) {
                    Ok(_) => {
                        sc.refresh_cache();
                        sc.set_status(format!("Updated parameter '{name}' = {expr}"), false);
                    }
                    Err(e) => sc.set_status(e, true),
                }
            }
            ui.separator();
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut sc.new_param_name).hint_text("name").desired_width(72.0));
                ui.add(egui::TextEdit::singleline(&mut sc.new_param_expr).hint_text("20 mm").desired_width(76.0));
                if ui.small_button("+ Add").clicked() && !sc.new_param_name.trim().is_empty() {
                    let nm = sc.new_param_name.trim().to_string();
                    let ex = sc.new_param_expr.trim().to_string();
                    let un = sc.new_param_unit.trim().to_string();
                    match sc.host.add_parameter(&nm, &ex, &un, "User parameter") {
                        Ok(_) => {
                            sc.param_edits.insert(nm.clone(), ex);
                            sc.set_status(format!("Added parameter '{nm}'"), false);
                        }
                        Err(e) => sc.set_status(e, true),
                    }
                }
            });
            ui.separator();
            ui.horizontal_wrapped(|ui| {
                if ui.small_button("Expose All → CaseSetup").clicked() {
                    let n = solidcraft_bridge::expose_solidcraft_params_to_project(&sc.host, project);
                    out.changed = true;
                    out.discrete_commit = true;
                    sc.set_status(format!("Exposed {n} CAD parameter(s) to Project CaseSetup"), false);
                }
                if ui.small_button("Pull Active Case → Rebuild").clicked() {
                    let ci = project.cases.cases.iter().position(|c| c.active).unwrap_or(0);
                    match solidcraft_bridge::apply_casesetup_to_solidcraft(&mut sc.host, &project.cases, ci) {
                        Ok(n) => {
                            sc.refresh_cache();
                            sc.set_status(format!("Applied {n} Case #{ci} param(s) & rebuilt B-rep"), false);
                        }
                        Err(e) => sc.set_status(e, true),
                    }
                }
            });
        }
        "parameters.graph" => {
            let params = sc.host.parameters();
            ui.label(RichText::new("Parameter Dependency Graph").strong());
            if params.is_empty() {
                ui.label(RichText::new("No user parameters defined.").small().weak());
            } else {
                let names: Vec<String> = params.iter().map(|p| p.name.clone()).collect();
                for p in &params {
                    let deps: Vec<&str> = names
                        .iter()
                        .filter(|n| **n != p.name && p.expression.contains(n.as_str()))
                        .map(String::as_str)
                        .collect();
                    let dep_str = if deps.is_empty() { "root".to_string() } else { format!("← {}", deps.join(", ")) };
                    ui.label(
                        RichText::new(format!("{} = {} ({:.4} m)  [{dep_str}]", p.name, p.expression, p.value_si))
                            .monospace()
                            .small(),
                    );
                }
            }
        }
        "config.table" | "config.configure" | "config.rules" | "config.preview" => {
            ui.label(RichText::new(format!("Configurations · {tool_id}")).strong());
            ui.label(
                RichText::new(format!(
                    "OMP Project Cases: {} case(s) · CAD Params: {}",
                    project.cases.cases.len(),
                    sc.host.parameters().len()
                ))
                .small()
                .weak(),
            );
            for (ci, c) in project.cases.cases.iter().enumerate() {
                ui.horizontal(|ui| {
                    let tag = if c.active { "● " } else { "○ " };
                    ui.label(RichText::new(format!("{tag}{}", c.name)).small());
                    if ui.small_button("Preview in CAD").clicked() {
                        match solidcraft_bridge::apply_casesetup_to_solidcraft(&mut sc.host, &project.cases, ci) {
                            Ok(n) => {
                                sc.refresh_cache();
                                sc.set_status(format!("Previewed Case '{}' ({n} param(s))", c.name), false);
                            }
                            Err(e) => sc.set_status(e, true),
                        }
                    }
                });
            }
            ui.separator();
            draw_generic_tool_form(ui, tool_id, sc);
        }
        "view.list" | "view.apply" | "view.save" | "view.rename" | "view.delete" | "view.navigate" => {
            ui.label(RichText::new("Named Views & Camera").strong());
            ui.horizontal_wrapped(|ui| {
                for (key, lbl) in [
                    ("iso", "Iso"),
                    ("front", "Front"),
                    ("back", "Back"),
                    ("right", "Right"),
                    ("left", "Left"),
                    ("top", "Top"),
                    ("bottom", "Bottom"),
                ] {
                    if ui.small_button(lbl).clicked() {
                        geom_nav::standard_view(view3d, key);
                        if key == "iso"
                            && let Some(b) = sc.bounds
                        {
                            geom_nav::fit(view3d, b);
                        }
                    }
                }
                if ui.small_button("Fit All").clicked()
                    && let Some(b) = sc.bounds
                {
                    geom_nav::fit(view3d, b);
                }
            });
            ui.checkbox(&mut view3d.ortho, "Orthographic projection");
            ui.separator();
            ui.horizontal(|ui| {
                ui.add(egui::TextEdit::singleline(&mut sc.new_view_name).hint_text("View name").desired_width(140.0));
                if ui.small_button("Save Current").clicked() {
                    let nm = sc.new_view_name.trim().to_string();
                    if !nm.is_empty() {
                        sc.saved_views.push(SavedNamedView {
                            name: nm.clone(),
                            yaw: view3d.yaw,
                            pitch: view3d.pitch,
                            dist: view3d.dist,
                            target: view3d.target,
                            ortho: view3d.ortho,
                        });
                        sc.new_view_name = format!("View {}", sc.saved_views.len() + 1);
                        sc.set_status(format!("Saved named view '{nm}'"), false);
                    }
                }
            });
            let mut apply_idx: Option<usize> = None;
            let mut delete_idx: Option<usize> = None;
            let mut commit_rename: Option<(usize, String)> = None;
            for (vi, sv) in sc.saved_views.iter().enumerate() {
                ui.horizontal(|ui| {
                    if sc.rename_view_idx == Some(vi) {
                        ui.add(egui::TextEdit::singleline(&mut sc.rename_view_buf).desired_width(110.0));
                        if ui.small_button("OK").clicked() {
                            let new_nm = sc.rename_view_buf.trim().to_string();
                            if !new_nm.is_empty() {
                                commit_rename = Some((vi, new_nm));
                            }
                            sc.rename_view_idx = None;
                        }
                    } else {
                        if ui.button(&sv.name).clicked() {
                            apply_idx = Some(vi);
                        }
                        if ui.small_button("Rename").clicked() {
                            sc.rename_view_idx = Some(vi);
                            sc.rename_view_buf = sv.name.clone();
                        }
                        if ui.small_button("×").clicked() {
                            delete_idx = Some(vi);
                        }
                    }
                });
            }
            if let Some((vi, new_nm)) = commit_rename
                && let Some(sv) = sc.saved_views.get_mut(vi)
            {
                sv.name = new_nm.clone();
                sc.set_status(format!("Renamed view to '{new_nm}'"), false);
            }
            if let Some(vi) = apply_idx
                && let Some(sv) = sc.saved_views.get(vi)
            {
                view3d.yaw = sv.yaw;
                view3d.pitch = sv.pitch;
                view3d.dist = sv.dist;
                view3d.target = sv.target;
                view3d.ortho = sv.ortho;
                sc.set_status(format!("Applied view '{}'", sv.name), false);
            }
            if let Some(vi) = delete_idx
                && vi < sc.saved_views.len()
            {
                let removed = sc.saved_views.remove(vi);
                sc.set_status(format!("Deleted view '{}'", removed.name), false);
            }
        }
        "solid.box" => {
            ui.horizontal_wrapped(|ui| {
                ui.label("Size:");
                numfield::bounded_drag(ui, &mut sc.box_dims_m[0], 1e-4, 50.0, |dv| {
                    dv.speed(0.002).prefix("L ").suffix(" m")
                });
                numfield::bounded_drag(ui, &mut sc.box_dims_m[1], 1e-4, 50.0, |dv| {
                    dv.speed(0.002).prefix("W ").suffix(" m")
                });
                numfield::bounded_drag(ui, &mut sc.box_dims_m[2], 1e-4, 50.0, |dv| {
                    dv.speed(0.002).prefix("H ").suffix(" m")
                });
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("Center:");
                numfield::bounded_drag(ui, &mut sc.box_center_m[0], -1e3, 1e3, |dv| {
                    dv.speed(0.002).prefix("x ").suffix(" m")
                });
                numfield::bounded_drag(ui, &mut sc.box_center_m[1], -1e3, 1e3, |dv| {
                    dv.speed(0.002).prefix("y ").suffix(" m")
                });
                numfield::bounded_drag(ui, &mut sc.box_center_m[2], -1e3, 1e3, |dv| {
                    dv.speed(0.002).prefix("z ").suffix(" m")
                });
            });
            operation_picker(ui, &mut sc.bool_op);
            if ui.button("Apply Box").clicked() {
                match sc.host.add_box_si(
                    sc.box_dims_m[0],
                    sc.box_dims_m[1],
                    sc.box_dims_m[2],
                    sc.box_center_m,
                    &sc.bool_op,
                ) {
                    Ok(_) => {
                        sc.refresh_cache();
                        sc.ribbon.active_tool = None;
                        sc.set_status("Added Box feature", false);
                    }
                    Err(e) => sc.set_status(e, true),
                }
            }
        }
        "solid.cylinder" | "solid.hole" => {
            let is_hole = tool_id == "solid.hole";
            if is_hole {
                sc.bool_op = "cut".to_string();
            }
            ui.horizontal_wrapped(|ui| {
                ui.label("Size:");
                numfield::bounded_drag(ui, &mut sc.cyl_r_m, 1e-4, 20.0, |dv| dv.speed(0.001).prefix("R ").suffix(" m"));
                numfield::bounded_drag(ui, &mut sc.cyl_h_m, 1e-4, 50.0, |dv| dv.speed(0.002).prefix("H ").suffix(" m"));
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("Center:");
                numfield::bounded_drag(ui, &mut sc.cyl_center_m[0], -1e3, 1e3, |dv| {
                    dv.speed(0.002).prefix("x ").suffix(" m")
                });
                numfield::bounded_drag(ui, &mut sc.cyl_center_m[1], -1e3, 1e3, |dv| {
                    dv.speed(0.002).prefix("y ").suffix(" m")
                });
                numfield::bounded_drag(ui, &mut sc.cyl_center_m[2], -1e3, 1e3, |dv| {
                    dv.speed(0.002).prefix("z ").suffix(" m")
                });
            });
            if !is_hole {
                operation_picker(ui, &mut sc.bool_op);
            }
            if ui.button(if is_hole { "Apply Cylindrical Cut Hole" } else { "Apply Cylinder" }).clicked() {
                match sc.host.add_cylinder_si(sc.cyl_r_m, sc.cyl_h_m, sc.cyl_center_m, &sc.bool_op) {
                    Ok(_) => {
                        sc.refresh_cache();
                        sc.ribbon.active_tool = None;
                        sc.set_status(if is_hole { "Cut cylindrical hole" } else { "Added Cylinder" }, false);
                    }
                    Err(e) => sc.set_status(e, true),
                }
            }
        }
        "solid.sphere" => {
            numfield::bounded_drag(ui, &mut sc.sphere_r_m, 1e-4, 20.0, |dv| {
                dv.speed(0.001).prefix("Radius ").suffix(" m")
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("Center:");
                numfield::bounded_drag(ui, &mut sc.sphere_center_m[0], -1e3, 1e3, |dv| {
                    dv.speed(0.002).prefix("x ").suffix(" m")
                });
                numfield::bounded_drag(ui, &mut sc.sphere_center_m[1], -1e3, 1e3, |dv| {
                    dv.speed(0.002).prefix("y ").suffix(" m")
                });
                numfield::bounded_drag(ui, &mut sc.sphere_center_m[2], -1e3, 1e3, |dv| {
                    dv.speed(0.002).prefix("z ").suffix(" m")
                });
            });
            operation_picker(ui, &mut sc.bool_op);
            if ui.button("Apply Sphere").clicked() {
                match sc.host.add_sphere_si(sc.sphere_r_m, sc.sphere_center_m, &sc.bool_op) {
                    Ok(_) => {
                        sc.refresh_cache();
                        sc.ribbon.active_tool = None;
                        sc.set_status("Added Sphere", false);
                    }
                    Err(e) => sc.set_status(e, true),
                }
            }
        }
        "solid.extrude" => {
            numfield::bounded_drag(ui, &mut sc.extrude_dist_m, 1e-4, 50.0, |dv| {
                dv.speed(0.002).prefix("Distance ").suffix(" m")
            });
            operation_picker(ui, &mut sc.bool_op);
            if ui.button("Apply Extrude (E)").clicked() {
                let res = sc.host.execute(
                    "solid.extrude",
                    json!({ "distance": sc.extrude_dist_m * M_TO_MM, "operation": sc.bool_op }),
                );
                match res {
                    Ok(_) => {
                        sc.refresh_cache();
                        sc.ribbon.active_tool = None;
                        sc.set_status("Extruded profile", false);
                    }
                    Err(e) => sc.set_status(e, true),
                }
            }
        }
        "solid.fillet" => {
            numfield::bounded_drag(ui, &mut sc.fillet_r_m, 1e-4, 5.0, |dv| {
                dv.speed(0.0005).prefix("Radius ").suffix(" m")
            });
            if ui.button("Fillet All Edges of Selected Body").clicked() {
                let body_name =
                    sc.cached_bodies.get(sc.selected_body).map(|b| b.name.clone()).unwrap_or_else(|| "Body1".into());
                let res = sc.host.execute(
                    "solid.fillet",
                    json!({ "body": body_name, "radius": sc.fillet_r_m * M_TO_MM, "all_edges": true }),
                );
                match res {
                    Ok(_) => {
                        sc.refresh_cache();
                        sc.ribbon.active_tool = None;
                        sc.set_status("Applied fillet", false);
                    }
                    Err(e) => sc.set_status(e, true),
                }
            }
        }
        "solid.chamfer" => {
            numfield::bounded_drag(ui, &mut sc.chamfer_d_m, 1e-4, 5.0, |dv| {
                dv.speed(0.0005).prefix("Distance ").suffix(" m")
            });
            if ui.button("Chamfer Selected Body").clicked() {
                let body_name =
                    sc.cached_bodies.get(sc.selected_body).map(|b| b.name.clone()).unwrap_or_else(|| "Body1".into());
                let res = sc.host.execute(
                    "solid.chamfer",
                    json!({ "body": body_name, "distance": sc.chamfer_d_m * M_TO_MM, "all_edges": true }),
                );
                match res {
                    Ok(_) => {
                        sc.refresh_cache();
                        sc.ribbon.active_tool = None;
                        sc.set_status("Applied chamfer", false);
                    }
                    Err(e) => sc.set_status(e, true),
                }
            }
        }
        "solid.shell" => {
            numfield::bounded_drag(ui, &mut sc.shell_t_m, 1e-4, 5.0, |dv| {
                dv.speed(0.0005).prefix("Wall thickness ").suffix(" m")
            });
            if ui.button("Apply Shell").clicked() {
                let body_name =
                    sc.cached_bodies.get(sc.selected_body).map(|b| b.name.clone()).unwrap_or_else(|| "Body1".into());
                let res =
                    sc.host.execute("solid.shell", json!({ "body": body_name, "thickness": sc.shell_t_m * M_TO_MM }));
                match res {
                    Ok(_) => {
                        sc.refresh_cache();
                        sc.ribbon.active_tool = None;
                        sc.set_status("Applied shell", false);
                    }
                    Err(e) => sc.set_status(e, true),
                }
            }
        }
        "sketch.rect" => {
            ui.horizontal_wrapped(|ui| {
                numfield::bounded_drag(ui, &mut sc.sk_rect[0], -1e5, 1e5, |dv| {
                    dv.speed(1.0).prefix("x1 ").suffix(" mm")
                });
                numfield::bounded_drag(ui, &mut sc.sk_rect[1], -1e5, 1e5, |dv| {
                    dv.speed(1.0).prefix("y1 ").suffix(" mm")
                });
                numfield::bounded_drag(ui, &mut sc.sk_rect[2], 0.1, 1e5, |dv| dv.speed(1.0).prefix("w ").suffix(" mm"));
                numfield::bounded_drag(ui, &mut sc.sk_rect[3], 0.1, 1e5, |dv| dv.speed(1.0).prefix("h ").suffix(" mm"));
            });
            if ui.button("Draw Rectangle (mm)").clicked() {
                let p1 = [sc.sk_rect[0], sc.sk_rect[1]];
                let p2 = [sc.sk_rect[0] + sc.sk_rect[2], sc.sk_rect[1] + sc.sk_rect[3]];
                match sc.host.execute("sketch.rect", json!({ "p1": p1, "p2": p2 })) {
                    Ok(_) => sc.set_status("Added sketch rectangle", false),
                    Err(e) => sc.set_status(e, true),
                }
            }
        }
        "sketch.circle" => {
            ui.horizontal_wrapped(|ui| {
                numfield::bounded_drag(ui, &mut sc.sk_circle[0], -1e5, 1e5, |dv| {
                    dv.speed(1.0).prefix("cx ").suffix(" mm")
                });
                numfield::bounded_drag(ui, &mut sc.sk_circle[1], -1e5, 1e5, |dv| {
                    dv.speed(1.0).prefix("cy ").suffix(" mm")
                });
                numfield::bounded_drag(ui, &mut sc.sk_circle[2], 0.1, 5000.0, |dv| {
                    dv.speed(1.0).prefix("r ").suffix(" mm")
                });
            });
            if ui.button("Draw Circle (mm)").clicked() {
                match sc.host.execute(
                    "sketch.circle",
                    json!({ "center": [sc.sk_circle[0], sc.sk_circle[1]], "radius": sc.sk_circle[2] }),
                ) {
                    Ok(_) => sc.set_status("Added sketch circle", false),
                    Err(e) => sc.set_status(e, true),
                }
            }
        }
        "sketch.line" => {
            ui.horizontal_wrapped(|ui| {
                numfield::bounded_drag(ui, &mut sc.sk_line[0], -1e5, 1e5, |dv| {
                    dv.speed(1.0).prefix("x1 ").suffix(" mm")
                });
                numfield::bounded_drag(ui, &mut sc.sk_line[1], -1e5, 1e5, |dv| {
                    dv.speed(1.0).prefix("y1 ").suffix(" mm")
                });
                numfield::bounded_drag(ui, &mut sc.sk_line[2], -1e5, 1e5, |dv| {
                    dv.speed(1.0).prefix("x2 ").suffix(" mm")
                });
                numfield::bounded_drag(ui, &mut sc.sk_line[3], -1e5, 1e5, |dv| {
                    dv.speed(1.0).prefix("y2 ").suffix(" mm")
                });
            });
            if ui.button("Draw Line (mm)").clicked() {
                match sc.host.execute(
                    "sketch.line",
                    json!({ "p1": [sc.sk_line[0], sc.sk_line[1]], "p2": [sc.sk_line[2], sc.sk_line[3]] }),
                ) {
                    Ok(_) => sc.set_status("Added sketch line", false),
                    Err(e) => sc.set_status(e, true),
                }
            }
        }
        "joint.create" | "joint.as_built" => {
            ui.horizontal(|ui| {
                ui.label("Name:");
                ui.add(egui::TextEdit::singleline(&mut sc.joint_name).desired_width(140.0));
            });
            ui.horizontal(|ui| {
                ui.label("Kind:");
                egui::ComboBox::from_id_salt("sc_joint_kind").selected_text(&sc.joint_kind).show_ui(ui, |ui| {
                    for k in ["revolute", "slider", "rigid", "cylindrical", "planar", "ball", "pin_slot"] {
                        ui.selectable_value(&mut sc.joint_kind, k.to_string(), k);
                    }
                });
            });
            let body_names: Vec<String> = sc.cached_bodies.iter().map(|b| b.name.clone()).collect();
            let max_a = body_names.len(); // 0 = Ground, 1..=len = body index + 1
            sc.joint_occ_a = sc.joint_occ_a.min(max_a);
            if !body_names.is_empty() {
                sc.joint_occ_b = sc.joint_occ_b.min(body_names.len() - 1);
            } else {
                sc.joint_occ_b = 0;
            }
            ui.horizontal_wrapped(|ui| {
                ui.label("Part A:");
                let a_lbl = if sc.joint_occ_a == 0 {
                    "Ground"
                } else {
                    body_names.get(sc.joint_occ_a - 1).map(String::as_str).unwrap_or("Ground")
                };
                egui::ComboBox::from_id_salt("sc_joint_occ_a").selected_text(a_lbl).width(100.0).show_ui(ui, |ui| {
                    ui.selectable_value(&mut sc.joint_occ_a, 0, "Ground");
                    for (bi, bn) in body_names.iter().enumerate() {
                        ui.selectable_value(&mut sc.joint_occ_a, bi + 1, bn);
                    }
                });
                ui.label("Part B:");
                let b_lbl = body_names.get(sc.joint_occ_b).map(String::as_str).unwrap_or("(none)");
                egui::ComboBox::from_id_salt("sc_joint_occ_b").selected_text(b_lbl).width(100.0).show_ui(ui, |ui| {
                    for (bi, bn) in body_names.iter().enumerate() {
                        ui.selectable_value(&mut sc.joint_occ_b, bi, bn);
                    }
                });
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("Origin:");
                numfield::bounded_drag(ui, &mut sc.joint_origin_m[0], -1e3, 1e3, |dv| {
                    dv.speed(0.002).prefix("x ").suffix(" m")
                });
                numfield::bounded_drag(ui, &mut sc.joint_origin_m[1], -1e3, 1e3, |dv| {
                    dv.speed(0.002).prefix("y ").suffix(" m")
                });
                numfield::bounded_drag(ui, &mut sc.joint_origin_m[2], -1e3, 1e3, |dv| {
                    dv.speed(0.002).prefix("z ").suffix(" m")
                });
            });
            ui.horizontal_wrapped(|ui| {
                ui.label("Axis:");
                numfield::bounded_drag(ui, &mut sc.joint_axis[0], -1.0, 1.0, |dv| dv.speed(0.05).prefix("ax "));
                numfield::bounded_drag(ui, &mut sc.joint_axis[1], -1.0, 1.0, |dv| dv.speed(0.05).prefix("ay "));
                numfield::bounded_drag(ui, &mut sc.joint_axis[2], -1.0, 1.0, |dv| dv.speed(0.05).prefix("az "));
            });
            if ui.button("Define Assembly Joint & Sync OMP Constraint").clicked() {
                let doc_name = sc.part_name.clone();
                let mut asm = solidcraft_bridge::host_to_assembly_asset(&mut sc.host, &doc_name, Some(&sc.material_id));
                let taken: BTreeSet<String> = asm
                    .joints
                    .iter()
                    .map(|j| j.id.clone())
                    .chain(
                        project
                            .assemblies
                            .iter()
                            .filter(|a| a.name == doc_name)
                            .flat_map(|a| a.joints.iter().map(|j| j.id.clone())),
                    )
                    .collect();
                let joint_id = (asm.joints.len() + 1..)
                    .map(|n| format!("joint_{n}"))
                    .find(|id| !taken.contains(id))
                    .unwrap_or_default();
                let a = if sc.joint_occ_a == 0 {
                    None
                } else {
                    asm.instances.get(sc.joint_occ_a - 1).map(|i| i.id.clone())
                };
                let b = asm
                    .instances
                    .get(sc.joint_occ_b)
                    .or_else(|| asm.instances.first())
                    .map(|i| i.id.clone())
                    .unwrap_or_else(|| "body_1".into());
                let ax_len = (sc.joint_axis[0].powi(2) + sc.joint_axis[1].powi(2) + sc.joint_axis[2].powi(2)).sqrt();
                let axis = if ax_len > 1e-9 {
                    [sc.joint_axis[0] / ax_len, sc.joint_axis[1] / ax_len, sc.joint_axis[2] / ax_len]
                } else {
                    [0.0, 0.0, 1.0]
                };
                let jname =
                    if sc.joint_name.trim().is_empty() { joint_id.clone() } else { sc.joint_name.trim().to_string() };
                asm.joints.push(omp_cad::AssemblyJoint {
                    id: joint_id,
                    name: jname,
                    kind: solidcraft_bridge::map_solidcraft_joint_kind(&sc.joint_kind),
                    part_a: a,
                    part_b: b,
                    frame_origin: sc.joint_origin_m,
                    axis,
                    axis_b: None,
                    limits: None,
                    motor: None,
                    offset_param: None,
                    source_mate: format!("solidcraft:{}", sc.joint_kind),
                });
                if let Some(j) = &asm.solidcraft_json {
                    sc.loaded_json.insert(doc_name.clone(), std::sync::Arc::<str>::from(j.as_str()));
                }
                sc.reconcile_seen = None;
                sc.saved_rev.insert(doc_name.clone(), sc.host.revision);
                sc.conflicts.remove(&doc_name);
                merge_project_assembly(project, asm);
                out.changed = true;
                out.discrete_commit = true;
                sc.ribbon.active_tool = None;
                sc.set_status(format!("Defined {} joint in the OMP Assembly '{doc_name}'", sc.joint_kind), false);
            }
        }
        "solid.move" => {
            let name = sc.cached_bodies.get(sc.selected_body).map(|b| b.name.clone());
            ui.label(RichText::new(format!("Body: {}", name.as_deref().unwrap_or("(none)"))).small());
            ui.horizontal_wrapped(|ui| {
                ui.label("Translate:");
                numfield::bounded_drag(ui, &mut sc.move_mm[0], -1e5, 1e5, |dv| {
                    dv.speed(0.5).prefix("x ").suffix(" mm")
                });
                numfield::bounded_drag(ui, &mut sc.move_mm[1], -1e5, 1e5, |dv| {
                    dv.speed(0.5).prefix("y ").suffix(" mm")
                });
                numfield::bounded_drag(ui, &mut sc.move_mm[2], -1e5, 1e5, |dv| {
                    dv.speed(0.5).prefix("z ").suffix(" mm")
                });
            });
            ui.horizontal(|ui| {
                ui.label("Nudge:");
                for (axis, lbl) in [(0usize, "X"), (1, "Y"), (2, "Z")] {
                    for (sign, s) in [(-1.0, "-"), (1.0, "+")] {
                        if ui.small_button(format!("{s}{lbl}")).clicked()
                            && let Some(n) = name.clone()
                        {
                            let mut t = [0.0; 3];
                            t[axis] = sign * sc.move_mm[axis].abs().max(1.0);
                            sc.run(
                                "solid.move",
                                json!({ "bodies": [n], "translate": t, "copy": false }),
                                format!("Moved '{n}'"),
                            );
                        }
                    }
                }
            });
            ui.checkbox(&mut sc.move_copy, "Copy instead of move");
            if ui.button("Apply Move").clicked()
                && let Some(n) = name
            {
                let t = sc.move_mm;
                if sc.run("solid.move", json!({ "bodies": [n], "translate": t, "copy": sc.move_copy }), "Moved body") {
                    sc.ribbon.active_tool = None;
                }
            }
        }
        _ => draw_generic_tool_form(ui, tool_id, sc),
    }
}

/// Writes the part being edited back to its project assembly (created on first write). An existing
/// assembly keeps its parts, instances and joints and only gets the new SolidCraft document; the
/// "Sync to OMP Assembly" button replaces all of it. An assembly whose stored document is not the
/// one this part was loaded from or last wrote is never overwritten: the part is marked in conflict
/// instead (see [`SolidCraftWorkspace::resolve_keep`]). Returns true when the project changed, so
/// the caller runs the normal edit path (dirty flag, undo step).
pub fn persist_part(sc: &mut SolidCraftWorkspace, project: &mut Project) -> bool {
    if sc.starter_pending {
        return false;
    }
    let name = sc.part_name.clone();
    let rev = sc.host.revision;
    if sc.saved_rev.get(&name) == Some(&rev) || sc.conflicts.contains(&name) {
        return false;
    }
    // Never silently persist an empty untouched SolidCraft host into project.assemblies.
    if sc.host.features().is_empty()
        && !sc.loaded_json.contains_key(&name)
        && stored_json_ref(project, &name).is_none()
    {
        sc.saved_rev.insert(name, rev);
        return false;
    }
    let Ok(json) = sc.host.to_design_json() else { return false };
    let stored = stored_json_ref(project, &name);
    if let Some(st) = stored
        && st != json
        && sc.loaded_json.get(&name).map(std::sync::Arc::as_ref) != Some(st)
    {
        sc.conflicts.insert(name);
        return false;
    }
    let changed = if let Some(asm) = project.assemblies.iter_mut().find(|a| a.name == name) {
        if asm.solidcraft_json.as_deref() == Some(json.as_str()) {
            false
        } else {
            asm.solidcraft_json = Some(json.clone());
            true
        }
    } else {
        let asm = solidcraft_bridge::host_to_assembly_asset(&mut sc.host, &name, Some(&sc.material_id));
        upsert_project_assembly(project, asm);
        true
    };
    sc.loaded_json.insert(name.clone(), std::sync::Arc::<str>::from(json));
    sc.saved_rev.insert(name, rev);
    sc.reconcile_seen = None;
    changed
}

/// Persists the CAD part of the open document (see [`persist_part`]). Unless `force`, waits for
/// the pointer to be released so a drag does not write on every frame.
pub fn persist_cad_part(d: &mut Doc, force: bool) -> bool {
    if !force && d.geom_editor.interacting {
        return false;
    }
    let Doc { project, geom_editor, .. } = d;
    persist_part(&mut geom_editor.solidcraft, project)
}

/// Makes the part of project asset `name` the one being edited: an open part of that name, else the
/// SolidCraft document stored in the assembly of that name, else a new empty part. A stored document
/// that cannot be read is never replaced by an empty part of the same name: the error is returned
/// and the part opens as "<name> (new)".
fn open_asset_part(sc: &mut SolidCraftWorkspace, project: &Project, name: &str) -> Result<(), String> {
    if sc.part_names().iter().any(|n| n == name) {
        sc.switch_part(name);
        return Ok(());
    }
    if let Some(json) = stored_json(project, name) {
        return match sc.open_part_json(name, &json) {
            Ok(()) => Ok(()),
            Err(e) => {
                let alt = sc.unique_part_name(project, &format!("{name} (new)"));
                sc.new_part_named(&alt);
                Err(format!(
                    "The stored CAD document of '{name}' could not be read ({e}); started '{alt}' instead, '{name}' is left as it is"
                ))
            }
        };
    }
    sc.new_part_named(name);
    Ok(())
}

/// Starting parameters offered for a command in the generic tool form.
fn tool_template(id: &str, sc: &SolidCraftWorkspace) -> String {
    let body = sc.cached_bodies.get(sc.selected_body).map(|b| b.name.clone()).unwrap_or_else(|| "Body1".into());
    match id {
        "solid.move" => json!({ "bodies": [body], "translate": [10, 0, 0], "copy": false }).to_string(),
        "solid.remove" => json!({ "bodies": [body] }).to_string(),
        "solid.revolve" => json!({ "angle": 360, "operation": "new" }).to_string(),
        "solid.mirror" => json!({ "bodies": [body] }).to_string(),
        "sketch.arc" => json!({}).to_string(),
        _ => "{}".to_string(),
    }
}

/// Form for any CAD command without a dedicated one. Built from the command's input schema
/// when the engine has one (numbers, switches, choices, body / feature / sketch picks from the
/// model, number lists); the JSON box stays under "Advanced". Failures are reported in the status
/// line with the engine's own message, which names the missing or wrong parameter.
fn draw_generic_tool_form(ui: &mut egui::Ui, tool_id: &str, sc: &mut SolidCraftWorkspace) {
    if tool_id.starts_with("omp.") {
        ui.label(
            RichText::new(
                "Open the OMP Physics or Inspect ribbon tabs and the model tree sections for this OMP command.",
            )
            .small()
            .weak(),
        );
        return;
    }
    let bodies: Vec<String> = sc.cached_bodies.iter().map(|b| b.name.clone()).collect();
    let feats = sc.host.features();
    let features: Vec<String> = feats.iter().map(|f| f.name.clone()).collect();
    let sketches: Vec<String> = feats.iter().filter(|f| f.kind.contains("Sketch")).map(|f| f.name.clone()).collect();
    let selected = sc.cached_bodies.get(sc.selected_body).map(|b| b.name.clone());
    let ctx = FormCtx { bodies: &bodies, features: &features, sketches: &sketches, selected_body: selected.as_deref() };
    if sc.cmd_form.cmd != tool_id {
        let schema = sc.host.command_input_schema(tool_id);
        let seed = sc.host.command_selection_params(tool_id);
        sc.cmd_form.reset(tool_id, schema, seed, &ctx);
        sc.tool_json = tool_template(tool_id, sc);
        sc.tool_json_for = tool_id.to_string();
    }
    let info = sc.host.command(tool_id);
    if let Some(c) = &info {
        ui.label(RichText::new(c.label).strong());
        if !c.params.is_empty() {
            ui.label(RichText::new(c.params).small().weak());
        }
    }
    let has_schema = sc.cmd_form.schema.is_some();
    if has_schema {
        sc.cmd_form.show(ui, &ctx);
    } else {
        ui.label(RichText::new("No parameter schema for this command: use the JSON box below.").small().weak());
    }
    let label = info.as_ref().map(|c| c.label).unwrap_or("command");
    let enabled = info.as_ref().is_none_or(|c| c.enabled);
    ui.horizontal(|ui| {
        if ui.add_enabled(enabled && has_schema, egui::Button::new("Run")).clicked() {
            let params = sc.cmd_form.params();
            sc.run(tool_id, params, format!("Ran {label}"));
        }
        if ui.small_button("Reset").clicked() {
            let schema = sc.cmd_form.schema.clone();
            let seed = sc.host.command_selection_params(tool_id);
            sc.cmd_form.reset(tool_id, schema, seed, &ctx);
        }
    });
    egui::CollapsingHeader::new(RichText::new("Advanced (JSON)").small())
        .id_salt("sc_tool_adv")
        .default_open(!has_schema)
        .show(ui, |ui| {
            ui.add(
                egui::TextEdit::multiline(&mut sc.tool_json).code_editor().desired_rows(3).desired_width(f32::INFINITY),
            );
            ui.horizontal(|ui| {
                if ui.add_enabled(enabled, egui::Button::new("Run JSON")).clicked() {
                    match serde_json::from_str::<Value>(&sc.tool_json) {
                        Ok(v) => {
                            sc.run(tool_id, v, format!("Ran {label}"));
                        }
                        Err(e) => sc.set_status(format!("Invalid JSON: {e}"), true),
                    }
                }
                if ui.small_button("From form").clicked() {
                    sc.tool_json = serde_json::to_string_pretty(&sc.cmd_form.params()).unwrap_or_else(|_| "{}".into());
                }
            });
        });
}

fn operation_picker(ui: &mut egui::Ui, op: &mut String) {
    ui.horizontal(|ui| {
        ui.label("Operation:");
        for k in ["new", "join", "cut", "intersect"] {
            ui.selectable_value(op, k.to_string(), k);
        }
    });
}

/// Replaces the project assembly of the same name (or adds it); returns its index.
fn upsert_project_assembly(project: &mut Project, asm: omp_cad::AssemblyAsset) -> usize {
    if let Some(idx) = project.assemblies.iter().position(|a| a.name == asm.name) {
        project.assemblies[idx] = asm;
        idx
    } else {
        project.assemblies.push(asm);
        project.assemblies.len() - 1
    }
}

/// Merges `asm` (rebuilt from the SolidCraft document) into the project assembly of the same name:
/// what the user set there stays (instance placement, fixed flags, roles and materials by id, joints
/// by id, part materials) and only new items are added; part geometry, exposed parameter values and
/// the SolidCraft document are updated. Adds the assembly when there is none. Returns its index.
fn merge_project_assembly(project: &mut Project, asm: omp_cad::AssemblyAsset) -> usize {
    let Some(idx) = project.assemblies.iter().position(|a| a.name == asm.name) else {
        project.assemblies.push(asm);
        return project.assemblies.len() - 1;
    };
    let cur = &mut project.assemblies[idx];
    for mut part in asm.parts {
        if let Some(old) = cur.parts.iter_mut().find(|p| p.id == part.id) {
            if old.material_id.is_some() {
                part.material_id = old.material_id.clone();
            }
            *old = part;
        } else {
            cur.parts.push(part);
        }
    }
    for inst in asm.instances {
        if !cur.instances.iter().any(|i| i.id == inst.id) {
            cur.instances.push(inst);
        }
    }
    for j in asm.joints {
        if !cur.joints.iter().any(|x| x.id == j.id) {
            cur.joints.push(j);
        }
    }
    for e in asm.exposed_params {
        if let Some(old) = cur.exposed_params.iter_mut().find(|x| x.name == e.name) {
            old.value = e.value;
            old.unit = e.unit;
            old.part_id = e.part_id;
            old.param_name = e.param_name;
        } else {
            cur.exposed_params.push(e);
        }
    }
    cur.solidcraft_json = asm.solidcraft_json;
    idx
}

/// Writes the assembly built from the part to the project (merged, or replacing the whole assembly
/// when `replace`) and records its document as the one this part was last written as.
fn store_assembly(sc: &mut SolidCraftWorkspace, project: &mut Project, replace: bool) -> usize {
    let name = sc.part_name.clone();
    let asm = solidcraft_bridge::host_to_assembly_asset(&mut sc.host, &name, Some(&sc.material_id));
    if let Some(j) = &asm.solidcraft_json {
        sc.loaded_json.insert(name.clone(), std::sync::Arc::<str>::from(j.as_str()));
    }
    sc.reconcile_seen = None;
    sc.saved_rev.insert(name.clone(), sc.host.revision);
    sc.conflicts.remove(&name);
    if replace { upsert_project_assembly(project, asm) } else { merge_project_assembly(project, asm) }
}

/// Imports a URDF or 3MF assembly as a new project assembly (never over an existing one).
fn import_assembly_file(
    sc: &mut SolidCraftWorkspace,
    project: &mut Project,
    out: &mut EditorOut,
    jump_to_stage: &mut Option<GeomEditorStage>,
) {
    let Some(path) = rfd::FileDialog::new().add_filter("URDF or 3MF assembly", &["urdf", "3mf"]).pick_file() else {
        return;
    };
    let is_3mf = path.extension().is_some_and(|e| e.eq_ignore_ascii_case("3mf"));
    let parsed = if is_3mf {
        std::fs::read(&path).map_err(|e| e.to_string()).and_then(|b| omp_cad::import_3mf(&b))
    } else {
        std::fs::read_to_string(&path).map_err(|e| e.to_string()).and_then(|t| omp_cad::import_urdf(&t))
    };
    match parsed {
        Ok(mut asm) => {
            let stem = path.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "Imported".into());
            let base = if asm.name.trim().is_empty() { stem } else { asm.name.clone() };
            let mut taken = project_names(project);
            taken.extend(sc.part_names());
            asm.name = unique_name(&taken, &base);
            let (n_parts, n_joints, name) = (asm.parts.len(), asm.joints.len(), asm.name.clone());
            project.assemblies.push(asm);
            out.changed = true;
            out.discrete_commit = true;
            *jump_to_stage = Some(GeomEditorStage::AssemblyMaterials);
            sc.set_status(format!("Imported assembly '{name}': {n_parts} part(s), {n_joints} joint(s)"), false);
        }
        Err(e) => sc.set_status(format!("Assembly import failed: {e}"), true),
    }
}

/// Shared confirmation modal for "Convert to OMP Model" across Stage 1 (CAD) and Stage 2 (Assembly),
/// offering explicit **Replace project** vs **Append to project** radio options and a clear summary
/// of bodies, joints, and motors to be created.
///
/// Returns `Some(Some(mode))` when confirmed, `Some(None)` when cancelled, or `None` while still open.
pub fn show_unified_convert_modal(
    ctx: &egui::Context,
    id_salt: &str,
    source_name: &str,
    n_bodies: usize,
    n_joints: usize,
    n_motors: usize,
    project: &Project,
    mode: &mut ConvertMode,
) -> Option<Option<ConvertMode>> {
    let mut decision: Option<Option<ConvertMode>> = None;
    let dark = ctx.theme() == egui::Theme::Dark;
    let accent_bg = theme::solid_accent_bg(dark);
    let accent_fg = theme::on_solid(accent_bg);
    let closed = super::detach::styled_modal(
        ctx,
        ("omp_unified_convert_modal", id_salt),
        "Convert to OMP model",
        440.0,
        |ui| {
            ui.label(format!(
                "Source: '{}' → {n_bodies} body(s), {n_joints} joint(s), {n_motors} motor(s).",
                source_name
            ));
            ui.add_space(6.0);
            ui.label(RichText::new("Target action:").strong().small());
            ui.radio_value(mode, ConvertMode::Replace, "Replace current project contents");
            ui.label(
                RichText::new(format!(
                    "Replaces the existing {} component(s), {} connection(s), {} geometry asset(s) and cases.",
                    project.components.len(),
                    project.connections.len(),
                    project.geometries.len()
                ))
                .small()
                .weak(),
            );
            ui.add_space(4.0);
            ui.radio_value(mode, ConvertMode::Append, "Append to current project");
            ui.label(
                RichText::new("Keeps existing model components and places converted bodies/joints cleanly below them on the model map.")
                    .small()
                    .weak(),
            );
            ui.add_space(6.0);
            ui.label(RichText::new("Edit > Undo restores the previous model.").small().weak());
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                let btn_lbl = match *mode {
                    ConvertMode::Replace => "Replace and convert",
                    ConvertMode::Append => "Append to model",
                };
                if ui.add(egui::Button::new(theme::semibold(btn_lbl).color(accent_fg)).fill(accent_bg)).clicked() {
                    decision = Some(Some(*mode));
                }
                if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    decision = Some(None);
                }
            });
        },
    );
    if closed && decision.is_none() {
        decision = Some(None);
    }
    decision
}

/// Applies `ConvertMode::Replace` or `ConvertMode::Append` for an `omp_cad::AssemblyAsset` onto `project`.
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
            let base_y = project.components.iter().map(|c| c.pos[1]).fold(80.0f32, f32::max)
                + if project.components.is_empty() { 0.0 } else { 140.0 };
            let min_new_y = rep.project.components.iter().map(|c| c.pos[1]).fold(f32::INFINITY, f32::min);
            let dy = if min_new_y.is_finite() { base_y - min_new_y } else { 0.0 };

            // Merge materials without overwriting existing project materials
            for m in rep.project.materials {
                if project.material(&m.id).is_none() {
                    project.materials.push(m);
                }
            }
            // Remap geometry asset IDs
            let mut geom_map: BTreeMap<u32, u32> = BTreeMap::new();
            for mut g in rep.project.geometries {
                let old_id = g.id;
                g.name = project.unique_geometry_name(&g.name);
                let new_id = project.add_geometry(g);
                geom_map.insert(old_id, new_id);
            }
            // Remap component IDs & offset Y position cleanly below existing map components
            let mut comp_map: BTreeMap<u32, u32> = BTreeMap::new();
            for c in rep.project.components {
                let old_id = c.id;
                let new_id = project.add(&c.kind, [c.pos[0], c.pos[1] + dy]);
                if let Some(dst) = project.comp_mut(new_id) {
                    dst.name = c.name;
                    dst.params = c.params;
                    dst.material = c.material;
                    dst.geom = c.geom.map(|mut gr| {
                        if let Some(&mapped) = geom_map.get(&gr.asset_id) {
                            gr.asset_id = mapped;
                        }
                        gr
                    });
                }
                comp_map.insert(old_id, new_id);
            }
            for cn in rep.project.connections {
                if let (Some(&a), Some(&b)) = (comp_map.get(&cn.a.comp), comp_map.get(&cn.b.comp)) {
                    let _ = project.connect_auto((a, &cn.a.interface), (b, &cn.b.interface));
                }
            }
            if geom_editor_asset.is_none() {
                *geom_editor_asset = geom_map.values().next().copied();
            }
            Ok(format!(
                "Appended '{}' to model: +{} bodies, +{} joints, +{} motors (Grübler DOF M = {}).",
                asm.name, rep.bodies_created, rep.joints_created, rep.motors_created, rep.migration.grubler_dof
            ))
        }
    }
}

/// Builds the OMP model of the part using the chosen `ConvertMode` (Replace or Append).
fn convert_to_model(
    sc: &mut SolidCraftWorkspace,
    project: &mut Project,
    geom_editor_asset: &mut Option<u32>,
    out: &mut EditorOut,
    mode: ConvertMode,
) {
    let idx = store_assembly(sc, project, false);
    let asm = project.assemblies[idx].clone();
    match apply_assembly_conversion(&asm, project, mode, geom_editor_asset) {
        Ok(msg) => {
            sc.bound_seen = *geom_editor_asset;
            out.changed = true;
            out.discrete_commit = true;
            sc.set_status(msg, false);
        }
        Err(e) => sc.set_status(format!("Convert to OMP Model failed: {e}"), true),
    }
}

/// Unified modal confirmation before "Convert to OMP Model" runs from Stage 1.
fn show_convert_dialog(
    ctx: &egui::Context,
    sc: &mut SolidCraftWorkspace,
    project: &mut Project,
    geom_editor_asset: &mut Option<u32>,
    out: &mut EditorOut,
) {
    if !sc.confirm_convert {
        return;
    }
    let n_bodies = sc.cached_bodies.len();
    let existing_asm = project.assemblies.iter().find(|a| a.name == sc.part_name);
    let n_joints = existing_asm.map(|a| a.joints.len()).unwrap_or_else(|| sc.host.joints_si().len());
    let n_motors = existing_asm.map(|a| a.joints.iter().filter(|j| j.motor.is_some()).count()).unwrap_or(0);

    if let Some(choice) = show_unified_convert_modal(
        ctx,
        "stage1",
        &sc.part_name,
        n_bodies,
        n_joints,
        n_motors,
        project,
        &mut sc.convert_mode,
    ) {
        sc.confirm_convert = false;
        if let Some(mode) = choice {
            convert_to_model(sc, project, geom_editor_asset, out, mode);
        }
    }
}

/// Banner of a part whose stored document was changed elsewhere while it has edits of its own.
fn draw_conflict_banner(
    ui: &mut egui::Ui,
    sc: &mut SolidCraftWorkspace,
    project: &mut Project,
    view3d: &mut View3D,
    dark: bool,
) {
    if !sc.conflicts.contains(&sc.part_name) {
        return;
    }
    egui::Frame::group(ui.style()).fill(ui.visuals().extreme_bg_color).show(ui, |ui| {
        ui.label(
            RichText::new(format!("The stored CAD document of '{}' was changed in the project (for example by undo) while this part has unsaved edits. Nothing was overwritten.", sc.part_name))
                .small()
                .color(theme::warn(dark)),
        );
        ui.horizontal_wrapped(|ui| {
            if ui.small_button("Reload stored").on_hover_text("Discard the edits of this part").clicked() {
                sc.resolve_reload(project);
                view3d.fitted = false;
            }
            if ui.small_button("Overwrite stored").on_hover_text("Keep the edits of this part").clicked() {
                sc.resolve_keep(project);
            }
            if ui.small_button("Save as new part").on_hover_text("Keep the edits under another name").clicked() {
                let n = sc.resolve_save_as(project);
                sc.set_status(format!("Saving the edits as '{n}'"), false);
            }
        });
    });
    ui.add_space(6.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ws_with_part(project: &mut Project) -> SolidCraftWorkspace {
        let mut sc = SolidCraftWorkspace::default();
        sc.init_starter(project);
        sc
    }

    fn edit(sc: &mut SolidCraftWorkspace) {
        sc.host
            .execute("solid.box", json!({ "length": 40, "width": 40, "height": 20, "operation": "new" }))
            .expect("box");
    }

    #[test]
    fn default_workspace_does_nothing_until_shown() {
        let mut project = Project::default();
        let mut sc = SolidCraftWorkspace::default();
        assert!(sc.starter_pending);
        assert!(sc.cached_preview.is_none(), "nothing is tessellated for a document that was never shown");
        assert!(!persist_part(&mut sc, &mut project), "an unshown workspace writes nothing");
        assert!(project.assemblies.is_empty());
    }

    #[test]
    fn starter_never_overwrites_a_stored_document() {
        let mut project = Project::default();
        // the project already has a stored assembly document
        let mut other = SolidCraftHost::new("MyBracket");
        other.execute("solid.box", json!({ "length": 10, "width": 10, "height": 10, "operation": "new" })).unwrap();
        let stored = other.to_design_json().unwrap();
        let mut asm = omp_cad::AssemblyAsset::new("MyBracket");
        asm.solidcraft_json = Some(stored.clone());
        project.assemblies.push(asm);

        let mut sc = ws_with_part(&mut project);
        assert_eq!(sc.part_name, "MyBracket", "the stored document is loaded");
        assert_eq!(sc.loaded_json.get("MyBracket").map(std::sync::Arc::as_ref), Some(stored.as_str()));
        assert!(!persist_part(&mut sc, &mut project), "loading writes nothing");
        assert_eq!(project.assemblies[0].solidcraft_json.as_deref(), Some(stored.as_str()));
    }

    #[test]
    fn blank_project_starts_empty_without_synthetic_bracket() {
        let mut project = Project::default();
        let mut sc = ws_with_part(&mut project);
        assert!(sc.host.features().is_empty(), "blank project has no fabricated starter features");
        assert!(!persist_part(&mut sc, &mut project), "empty host is never persisted");
        assert!(project.assemblies.is_empty());
    }

    #[test]
    fn starter_name_avoids_assets_that_cannot_be_read_and_geometry_names() {
        let mut project = Project::default();
        let mut asm = omp_cad::AssemblyAsset::new("BrokenPart");
        asm.solidcraft_json = Some("not a document".into());
        project.assemblies.push(asm);
        let mut sc = ws_with_part(&mut project);
        assert_eq!(sc.part_name, "BrokenPart (new)");
        assert!(sc.status_is_err, "the unreadable document is reported");
        edit(&mut sc);
        assert!(persist_part(&mut sc, &mut project));
        assert_eq!(
            project.assemblies.iter().find(|a| a.name == "BrokenPart").unwrap().solidcraft_json.as_deref(),
            Some("not a document")
        );
        assert!(project.assemblies.iter().any(|a| a.name == "BrokenPart (new)"));
    }

    #[test]
    fn new_part_names_are_unique_against_the_project() {
        let mut project = Project::default();
        project.assemblies.push(omp_cad::AssemblyAsset::new("Part"));
        let mut sc = ws_with_part(&mut project);
        assert_eq!(sc.new_part(&project), "Part 2");
        assert_eq!(sc.new_part(&project), "Part 3");
    }

    #[test]
    fn edits_are_written_once_and_a_changed_store_is_not_overwritten() {
        let mut project = Project::default();
        let mut sc = ws_with_part(&mut project);
        let name = sc.part_name.clone();
        assert!(!persist_part(&mut sc, &mut project), "nothing edited yet");
        edit(&mut sc);
        assert!(sc.has_pending_persist());
        assert!(persist_part(&mut sc, &mut project));
        assert!(!persist_part(&mut sc, &mut project), "unchanged revision is not written again");
        assert!(!sc.has_pending_persist());

        // someone else changes the stored document, then this part is edited
        project.assemblies.iter_mut().find(|a| a.name == name).unwrap().solidcraft_json =
            Some("changed elsewhere".into());
        edit(&mut sc);
        assert!(!persist_part(&mut sc, &mut project));
        assert!(sc.conflicts.contains(&name));
        assert_eq!(project.assemblies[0].solidcraft_json.as_deref(), Some("changed elsewhere"));
        assert!(!sc.has_pending_persist(), "a conflict does not retry every frame");

        // keeping the edits overwrites on the next write
        sc.resolve_keep(&project);
        assert!(persist_part(&mut sc, &mut project));
        assert_ne!(project.assemblies[0].solidcraft_json.as_deref(), Some("changed elsewhere"));
    }

    #[test]
    fn save_as_new_name_leaves_the_stored_document() {
        let mut project = Project::default();
        let mut sc = ws_with_part(&mut project);
        let name = sc.part_name.clone();
        edit(&mut sc);
        persist_part(&mut sc, &mut project);
        project.assemblies[0].solidcraft_json = Some("changed elsewhere".into());
        edit(&mut sc);
        persist_part(&mut sc, &mut project);
        let new = sc.resolve_save_as(&project);
        assert_ne!(new, name);
        assert!(persist_part(&mut sc, &mut project));
        assert_eq!(project.assemblies.len(), 2);
        assert_eq!(
            project.assemblies.iter().find(|a| a.name == name).unwrap().solidcraft_json.as_deref(),
            Some("changed elsewhere")
        );
    }

    #[test]
    fn project_undo_reloads_a_part_without_edits() {
        let mut project = Project::default();
        let mut sc = ws_with_part(&mut project);
        edit(&mut sc);
        persist_part(&mut sc, &mut project);
        let first = project.assemblies[0].solidcraft_json.clone().unwrap();
        let features_before = sc.host.features().len();
        edit(&mut sc);
        persist_part(&mut sc, &mut project);
        assert!(sc.host.features().len() > features_before);
        // project undo brings back the older document
        project.assemblies[0].solidcraft_json = Some(first);
        assert!(sc.reconcile(&project), "the part follows the project");
        assert_eq!(sc.host.features().len(), features_before);
        assert!(!sc.has_pending_persist());
        assert!(!sc.reconcile(&project), "stable once reloaded");
    }

    #[test]
    fn unreadable_stored_document_is_not_replaced_by_an_empty_part() {
        let mut project = Project::default();
        let mut asm = omp_cad::AssemblyAsset::new("Bracket");
        asm.solidcraft_json = Some("broken".into());
        project.assemblies.push(asm);
        let mut sc = ws_with_part(&mut project);
        let err = open_asset_part(&mut sc, &project, "Bracket").unwrap_err();
        assert!(err.contains("could not be read"));
        assert_eq!(sc.part_name, "Bracket (new)");
        edit(&mut sc);
        persist_part(&mut sc, &mut project);
        assert_eq!(
            project.assemblies.iter().find(|a| a.name == "Bracket").unwrap().solidcraft_json.as_deref(),
            Some("broken")
        );
    }

    #[test]
    fn rename_moves_the_assembly_and_the_bound_geometry_and_creates_nothing() {
        let mut project = Project::default();
        let mut sc = ws_with_part(&mut project);
        let old = sc.part_name.clone();
        edit(&mut sc);
        persist_part(&mut sc, &mut project);
        let gid = project.add_geometry(omp::geom::GeometryAsset::default());
        project.geometry_mut(gid).unwrap().name = old.clone();
        sc.bound_seen = Some(gid);

        assert_eq!(sc.rename_part(&mut project, "  Bracket B ").unwrap(), true);
        assert_eq!(sc.part_name, "Bracket B");
        assert_eq!(project.assemblies.len(), 1);
        assert_eq!(project.assemblies[0].name, "Bracket B");
        assert_eq!(project.geometry(gid).unwrap().name, "Bracket B");
        assert!(!persist_part(&mut sc, &mut project), "the rename is not a document change");
        assert!(sc.rename_part(&mut project, "").is_err());
        project.assemblies.push(omp_cad::AssemblyAsset::new("Taken"));
        assert!(sc.rename_part(&mut project, "Taken").is_err());
        assert_eq!(sc.part_name, "Bracket B");
    }

    #[test]
    fn merge_keeps_what_the_assembly_stage_set() {
        let mut project = Project::default();
        let mut sc = ws_with_part(&mut project);
        edit(&mut sc);
        let idx = store_assembly(&mut sc, &mut project, false);
        {
            let asm = &mut project.assemblies[idx];
            assert!(!asm.instances.is_empty());
            asm.instances[0].fixed = !asm.instances[0].fixed;
            asm.instances[0].material_override = Some("brass".into());
            asm.joints.push(omp_cad::AssemblyJoint {
                id: "mine".into(),
                name: "mine".into(),
                kind: solidcraft_bridge::map_solidcraft_joint_kind("revolute"),
                part_a: None,
                part_b: "x".into(),
                frame_origin: [0.0; 3],
                axis: [0.0, 0.0, 1.0],
                axis_b: None,
                limits: None,
                motor: None,
                offset_param: None,
                source_mate: String::new(),
            });
        }
        let (fixed, joints) = (project.assemblies[idx].instances[0].fixed, project.assemblies[idx].joints.len());
        let idx2 = store_assembly(&mut sc, &mut project, false);
        assert_eq!(idx, idx2);
        assert_eq!(project.assemblies[idx].instances[0].fixed, fixed);
        assert_eq!(project.assemblies[idx].instances[0].material_override.as_deref(), Some("brass"));
        assert_eq!(project.assemblies[idx].joints.len(), joints, "joints stay");
        store_assembly(&mut sc, &mut project, true);
        assert!(project.assemblies[idx].joints.iter().all(|j| j.id != "mine"), "Sync replaces everything");
    }

    #[test]
    fn merged_visible_bodies_number_faces_from_zero() {
        let mut sc = SolidCraftWorkspace::default();
        edit(&mut sc);
        sc.refresh_cache();
        let n = sc.cached_bodies.len();
        assert_eq!(sc.body_faces.len(), n);
        assert_eq!(sc.body_faces[0].0, 0);
        sc.hidden_bodies.insert(sc.cached_bodies[0].name.clone());
        sc.invalidate_preview();
        assert_eq!(sc.body_faces[0], (0, 0), "a hidden body has no faces");
    }
}
