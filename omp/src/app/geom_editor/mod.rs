//! Unified Geometry Workspace (`Design` | `Physics Setup` | `Interfaces and Regions` | `Mesh`):
//! - Unified Geometry ribbon (`Workspace` switcher, `Part` switcher, and stage command groups) plus
//!   a transient contextual strip for face quick actions (`Create interface`, `Assign material`,
//!   `Refine mesh here`) and brief status messages.
//! - `Design`: native embedded SolidCraft `SolveApp` (`EmbeddedCadEditor`) when `wgpu` is active,
//!   read-only software `View3D` fallback when `wgpu` is unavailable, or OMP 3D preview with lazy
//!   `Edit in CAD` conversion for legacy `GeomOp`-only models.
//! - `Physics Setup`: per-occurrence materials, `PhysicsRole`, grounded/fixed flags, joint motors,
//!   native CAD joints, live read-only auto-linked Case parameters, simulation prep, and one-click
//!   Convert to OMP Model.
//! - `Interfaces and Regions`: named boundary interfaces, geometry regions, persistent
//!   `GeomSelector::FaceName` face/edge/point selection, and explicit unresolved-face repair.
//! - `Mesh`: conforming FE meshing, sizing, refinement, quality diagnostics, and node overrides.

mod assembly;
mod inspector;
mod left_rail;
mod op_editors;
mod state;
mod viewport;

pub(crate) use left_rail::used_by_and_bind_ui;
pub(crate) use state::{EditorOut, GeomViewTarget, asset_consumers, default_mesh_spec};
pub use state::{GEOMETRY_IMPORT_EXTS, GeomEditorStage, GeomEditorState, GeomPickMode, GeomStep, import_geometry_file};
pub(crate) use viewport::sync_model_preview_mode;

use crate::app::cad_workspace::{self, CachedMaterialRow};
use crate::app::canvas::Selection;
use crate::app::doc::Doc;
use crate::app::geom_nav;
use crate::app::icons::{self, Icon, ui as ic};
use crate::app::props::ExprCtx;
use crate::app::ribbon::{self, GeomSubView, InspectorPage, RibbonAction, Workspace};
use crate::app::theme;
use crate::app::view3d::DrawOpts;
use crate::app::viewkit::{self, Severity};
use crate::app::{View, detach};
use assembly::{assembly_inspector_contents, assembly_viewport_overlays, dispatch_asm_cmd, show_assembly_convert_modal};
use eframe::egui::{
    self, Align, Color32, Layout, Rect, RichText, Sense, Stroke, UiBuilder, Vec2, ViewportCommand, vec2,
};
use eframe::egui_wgpu::RenderState;
use inspector::{
    cad_feature_inspector_contents, interfaces_regions_inspector_contents, mesh_inspector_contents,
};
use left_rail::{show_delete_modal, show_unit_import_modal, trigger_unified_import_dialog};
use omp::geom::eval::case_env;
use omp::geom::mesh::resolve_interfaces;
use omp::geom::sync::{
    prune_dangling_geom_connections, rename_feature, rename_interface, rename_region, sync_geometries,
};
use omp::geom::watch::{count_watched_files, poll_watched_geometries, sync_stamps};
use omp::geom::{GeomDim, GeomEntityKind, GeomInterfaceDef, GeometryAsset, RegionTag};
use omp::model::Project;
use omp::run::Snapshot;
use state::*;
use std::sync::mpsc::channel;
use std::time::Duration;
use viewport::{viewport_3d, viewport_3d_mesh};

/// Releases GPU viewport textures held by the embedded SolidCraft editor when leaving Geometry
/// or at frame end.
pub fn retain_cad_views(d: &mut Doc, render_state: Option<&RenderState>) {
    if let Some(ed) = d.geom_editor.embedded_cad.as_mut() {
        ed.retain_view_pictures(render_state);
    }
}

/// Polls watched external geometry files on `d` while the Geometry workspace is not on screen.
/// Returns `true` if any geometry asset reloaded from disk.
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

/// Says what deleting an interface took with it, and offers to undo.
fn report_removed_interface(ctx: &egui::Context, d: &mut Doc, connections: usize) {
    let Some(name) = d.geom_editor.removed_iface.take() else { return };
    let msg = match connections {
        0 => format!("Removed interface '{name}'"),
        n => format!("Removed interface '{name}' and {}", viewkit::plural(n, "connection")),
    };
    let severity = if connections > 0 { Severity::Warn } else { Severity::Info };
    d.geom_editor.cad_ui.set_status(msg, severity);
    d.geom_editor.cad_ui.status_undo = true;
    ctx.request_repaint();
}

/// Renders the Geometry workspace directly inside the main window's `Workspace::Geometry` central stage.
pub fn show_embedded(
    ui: &mut egui::Ui,
    d: &mut Doc,
    render_state: Option<&RenderState>,
    inspector: InspectorPage,
    ribbon_actions: &mut Vec<RibbonAction>,
) {
    let dark = ui.visuals().dark_mode;
    if d.geom_editor.last_synced_dark != Some(dark) {
        theme::sync_solidcraft(dark);
        d.geom_editor.last_synced_dark = Some(dark);
    }

    if d.project.cad_documents.is_empty() && d.project.assemblies.iter().any(|a| a.solidcraft_json.is_some()) {
        let _ = omp::migrate::migrate(&mut d.project);
    }
    d.geom_editor.reconcile_selection(&d.project);

    d.geom_editor.stage = match d.geom_sub {
        GeomSubView::Cad | GeomSubView::Sketch => GeomEditorStage::SketchCad,
        GeomSubView::Assembly => GeomEditorStage::AssemblyMaterials,
        GeomSubView::Interfaces => GeomEditorStage::InterfacesRegions,
        GeomSubView::Mesh => GeomEditorStage::MeshingInterfaces,
    };

    // Consume pending command queued by the app's workflow ribbon.
    let cad_cmd: Option<String> = ui.ctx().data_mut(|m| {
        let id = egui::Id::unique("omp_cad_cmd");
        let v = m.get_temp::<String>(id);
        if v.is_some() {
            m.remove::<String>(id);
        }
        v
    });

    let mut cmd_out = EditorOut { changed: false, discrete_commit: false, select_comp: None, renames: Vec::new() };
    // Ensure a CadDocument's synced GeometryAsset exists BEFORE dispatching frame-1 commands
    // (e.g. `mesh.generate`, `mesh.size`, `mesh.add_interface`, `mesh.region`).
    if cad_cmd.as_deref().is_some_and(|c| c.starts_with("mesh."))
        || matches!(
            d.geom_editor.stage,
            GeomEditorStage::InterfacesRegions | GeomEditorStage::MeshingInterfaces
        )
    {
        ensure_cad_bodies_synced(d, &mut cmd_out);
    }
    if let Some(cmd) = cad_cmd {
        dispatch_embedded_cmd(ui.ctx(), &cmd, d, render_state, &mut cmd_out);
    }

    if (d.geom_editor.pick_mode != GeomPickMode::None || d.geom_editor.node_edit)
        && !ui.ctx().egui_wants_keyboard_input()
        && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape))
    {
        d.geom_editor.pick_mode = GeomPickMode::None;
        d.geom_editor.node_edit = false;
        d.geom_editor.last_brush_pt = None;
    }

    let mut out = editor_contents_impl(ui, d, render_state, true, inspector, Some(ribbon_actions));
    out.changed |= cmd_out.changed;
    out.discrete_commit |= cmd_out.discrete_commit;
    if out.select_comp.is_none() {
        out.select_comp = cmd_out.select_comp;
    }

    // Two-way sync back to `d.geom_sub`.
    d.geom_sub = match d.geom_editor.stage {
        GeomEditorStage::SketchCad => GeomSubView::Cad,
        GeomEditorStage::AssemblyMaterials => GeomSubView::Assembly,
        GeomEditorStage::InterfacesRegions => GeomSubView::Interfaces,
        GeomEditorStage::MeshingInterfaces => GeomSubView::Mesh,
    };
    d.geom_editor.last_geom_sub = Some(d.geom_sub);

    let ptr_down = ui.input(|i| i.pointer.any_down());
    let typing =
        ui.ctx().egui_wants_keyboard_input() && (out.changed || d.edit_at.elapsed() < Duration::from_millis(900));
    d.geom_editor.interacting = ptr_down || typing;

    if out.changed {
        sync_geometries(&mut d.project);
        let cut = prune_dangling_geom_connections(&mut d.project);
        report_removed_interface(ui.ctx(), d, cut);
        d.touch();
        if out.discrete_commit {
            d.commit();
        }
    }
    if let Some(cid) = out.select_comp {
        d.canvas.selected = Some(Selection::Comp(cid));
        d.set_workspace(Workspace::Model);
    }
    retain_cad_views(d, render_state);
}

fn ensure_cad_bodies_synced(d: &mut Doc, out: &mut EditorOut) {
    if d.geom_editor.selected_asset.is_none()
        && let Some(doc_id) = cad_workspace::resolve_active_cad_doc_id(&d.geom_editor, &d.project)
    {
        let Doc { project, geom_editor, .. } = d;
        cad_workspace::refresh_cached_bodies(geom_editor, project, false);
        if !geom_editor.cad_ui.cached_bodies.is_empty() {
            let ids = omp::geom::solidcraft_bridge::sync_cad_document_bodies(
                project,
                &doc_id,
                &geom_editor.cad_ui.cached_bodies,
            );
            geom_editor.selected_asset = ids.first().copied();
            if !ids.is_empty() {
                out.changed = true;
            }
        }
    }
}

fn bound_fe_expected_shapes(
    project: &Project,
    consumers: &[(u32, String, String, bool)],
) -> Vec<(String, omp::fe::ElemShape)> {
    let mut out = Vec::new();
    for &(cid, ref kind, ref display_name, in_active) in consumers {
        if !in_active || !omp::library::is_kind_family(kind, "fe") {
            continue;
        }
        let Some(comp) = project.components.iter().find(|c| c.id == cid) else {
            continue;
        };
        let Some(omp::model::Value::Choice(label)) = comp.params.get("element") else {
            continue;
        };
        if let Some(info) = omp::fe::elem_info(label) {
            out.push((display_name.clone(), info.shape));
        }
    }
    out
}

fn dispatch_embedded_cmd(
    ctx: &egui::Context,
    cmd: &str,
    d: &mut Doc,
    render_state: Option<&RenderState>,
    out: &mut EditorOut,
) {
    match cmd {
        "geom.new_cad" | "geom.new_3d" => {
            let Doc { project, geom_editor, .. } = d;
            cad_workspace::create_new_cad_document(geom_editor, project, render_state);
            geom_editor.stage = GeomEditorStage::SketchCad;
            out.changed = true;
            out.discrete_commit = true;
            return;
        }
        "file.import" | "asm.insert" | "geom.import_file" => {
            let (ch, dc) = trigger_unified_import_dialog(ctx, &mut d.project, &mut d.geom_editor, render_state);
            out.changed |= ch;
            out.discrete_commit |= dc;
            return;
        }
        _ => {}
    }

    if cmd.starts_with("asm.") || cmd.starts_with("prep.") {
        d.geom_editor.stage = GeomEditorStage::AssemblyMaterials;
        dispatch_asm_cmd(cmd, d, out);
        return;
    }
    if cmd == "mesh.add_interface" || cmd.starts_with("mesh.pick.") || cmd == "mesh.region" {
        d.geom_editor.stage = GeomEditorStage::InterfacesRegions;
        dispatch_mesh_cmd(ctx, cmd, d, out);
        return;
    }
    if cmd.starts_with("mesh.") {
        d.geom_editor.stage = GeomEditorStage::MeshingInterfaces;
        dispatch_mesh_cmd(ctx, cmd, d, out);
        return;
    }
    if cmd == "inspect.edges" || cmd == "inspect.measure" {
        match d.geom_editor.stage {
            GeomEditorStage::AssemblyMaterials => dispatch_asm_cmd(cmd, d, out),
            GeomEditorStage::InterfacesRegions | GeomEditorStage::MeshingInterfaces => {
                dispatch_mesh_cmd(ctx, cmd, d, out)
            }
            GeomEditorStage::SketchCad => {}
        }
    }
}

fn dispatch_mesh_cmd(ctx: &egui::Context, cmd: &str, d: &mut Doc, out: &mut EditorOut) {
    match cmd {
        "mesh.generate" => {
            d.geom_editor.step = GeomStep::Meshing;
            d.geom_editor.pick_mode = GeomPickMode::None;
            if let Some(aid) = d.geom_editor.selected_asset
                && let Some(asset) = d.project.geometry_mut(aid)
            {
                let dim = asset.dim;
                let sp = asset.mesh_spec.get_or_insert_with(|| default_mesh_spec(dim));
                if !sp.enabled {
                    sp.enabled = true;
                    out.changed = true;
                    out.discrete_commit = true;
                }
            }
            d.geom_editor.last_mesh_key.clear();
            d.geom_editor.mesh_failed = None;
            d.geom_editor.mesh_now = true;
            d.geom_editor.mesh_asked = true;
        }
        "mesh.size" => {
            d.geom_editor.step = GeomStep::Meshing;
            d.geom_editor.pick_mode = GeomPickMode::None;
            if let Some(aid) = d.geom_editor.selected_asset
                && let Some(asset) = d.project.geometry_mut(aid)
            {
                let dim = asset.dim;
                let sp = asset.mesh_spec.get_or_insert_with(|| default_mesh_spec(dim));
                if !sp.enabled {
                    sp.enabled = true;
                    out.changed = true;
                    out.discrete_commit = true;
                }
            }
            d.geom_editor.focus_size = true;
        }
        "mesh.auto_size" => {
            d.geom_editor.step = GeomStep::Meshing;
            d.geom_editor.pick_mode = GeomPickMode::None;
            if let Some(aid) = d.geom_editor.selected_asset
                && let Some(asset) = d.project.geometry_mut(aid)
            {
                let dim = asset.dim;
                let sp = asset.mesh_spec.get_or_insert_with(|| default_mesh_spec(dim));
                if !sp.ext.sizing.as_ref().is_some_and(|s| s.is_field()) {
                    let faces = sp.ext.sizing.take().map(|s| s.faces).unwrap_or_default();
                    sp.ext.sizing =
                        Some(omp::fe::sizing::SizingSpec { faces, ..omp::fe::sizing::SizingSpec::automatic() });
                }
                out.changed = true;
                out.discrete_commit = true;
            }
            d.geom_editor.open_advanced = true;
            d.geom_editor.set_status("Automatic sizing: finer at curved surfaces and in narrow gaps. Refined faces are kept; adjust under Advanced meshing.");
        }
        "mesh.quality" | "mesh.check" => {
            d.geom_editor.step = GeomStep::Meshing;
            d.geom_editor.pick_mode = GeomPickMode::None;
            if cmd == "mesh.check" {
                d.geom_editor.show_bad_elements = !d.geom_editor.show_bad_elements;
            }
            if cmd == "mesh.quality" {
                d.geom_editor.open_quality = true;
            }
            if d.geom_editor.last_mesh.is_none() {
                d.geom_editor.mesh_now = true;
                d.geom_editor.mesh_asked = true;
            }
        }
        "mesh.add_interface" => {
            d.geom_editor.step = GeomStep::Setup;
            d.geom_editor.node_edit = false;
            if let Some(aid) = d.geom_editor.selected_asset
                && let Some(asset) = d.project.geometry_mut(aid)
            {
                let name = new_interface_name(asset);
                let (entity_kind, pick) = match asset.dim {
                    GeomDim::D1 => (GeomEntityKind::Point, GeomPickMode::PickPoint),
                    GeomDim::D2 => (GeomEntityKind::Line, GeomPickMode::PickEdge),
                    GeomDim::D3 => (GeomEntityKind::Face, GeomPickMode::PickFace),
                };
                asset.interfaces.push(new_interface(name.clone(), entity_kind));
                d.geom_editor.selected_iface = Some(name.clone());
                d.geom_editor.pick_mode = pick;
                d.geom_editor.set_status(format!("Added interface '{name}' — click in the viewport to pick geometry"));
                out.changed = true;
                out.discrete_commit = true;
            } else {
                d.geom_editor.set_status_as(Severity::Warn, "Create or select a geometry asset first");
            }
        }
        "mesh.pick.faces" | "mesh.pick.edges" | "mesh.pick.points" => {
            d.geom_editor.step = GeomStep::Setup;
            d.geom_editor.node_edit = false;
            let (mode, lbl) = match cmd {
                "mesh.pick.faces" => (GeomPickMode::PickFace, "face"),
                "mesh.pick.edges" => (GeomPickMode::PickEdge, "edge"),
                _ => (GeomPickMode::PickPoint, "point"),
            };
            if d.geom_editor.pick_mode == mode {
                d.geom_editor.pick_mode = GeomPickMode::None;
                d.geom_editor.set_status("Viewport picking cancelled");
            } else {
                d.geom_editor.pick_mode = mode;
                let target = match &d.geom_editor.selected_iface {
                    Some(name) => format!("add it to '{name}'"),
                    None => "start a new interface".into(),
                };
                d.geom_editor.set_status(format!("Click a {lbl} in the viewport to {target}"));
            }
        }
        "mesh.region" => {
            d.geom_editor.step = GeomStep::Setup;
            if let Some(aid) = d.geom_editor.selected_asset
                && let Some(asset) = d.project.geometry_mut(aid)
            {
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
                d.geom_editor.set_status(format!("Added region '{name}'"));
                out.changed = true;
                out.discrete_commit = true;
            } else {
                d.geom_editor.set_status_as(Severity::Warn, "Create or select a geometry asset first");
            }
        }
        "inspect.measure" => {
            let (unit, k) = length_unit(ctx);
            let msg = d.geom_editor.last_good_eval.as_ref().map(|eval| {
                let p = &eval.preview.props;
                format!(
                    "Volume = {} {unit}³, area = {} {unit}²",
                    omp::model::fmt_num(p.volume * k.powi(3)),
                    omp::model::fmt_num(p.area * k * k)
                )
            });
            match msg {
                Some(msg) => d.geom_editor.set_status(msg),
                None => d.geom_editor.set_status_as(Severity::Warn, "No evaluated geometry available to measure"),
            }
        }
        "mesh.section" => {
            d.geom_editor.step = GeomStep::Meshing;
            d.geom_editor.section.on = !d.geom_editor.section.on;
        }
        "inspect.edges" => {
            d.geom_editor.show_edges = !d.geom_editor.show_edges;
            d.geom_editor.set_status(if d.geom_editor.show_edges {
                "Boundary edge overlay enabled"
            } else {
                "Boundary edge overlay hidden"
            });
        }
        "file.import" => {
            let (ch, dc) = trigger_unified_import_dialog(ctx, &mut d.project, &mut d.geom_editor, None);
            out.changed |= ch;
            out.discrete_commit |= dc;
        }
        _ => {}
    }
}

/// First free `iface_N` name of `asset`.
fn new_interface_name(asset: &GeometryAsset) -> String {
    let taken = |n: &usize| asset.interfaces.iter().any(|i| i.name == format!("iface_{n}"));
    let n = (asset.interfaces.len() + 1..).find(|n| !taken(n)).unwrap_or_default();
    format!("iface_{n}")
}

/// An interface without selectors.
fn new_interface(name: String, entity_kind: GeomEntityKind) -> GeomInterfaceDef {
    GeomInterfaceDef {
        name,
        entity_kind,
        selectors: Vec::new(),
        surface_only: true,
        frame_axis: None,
        default_domain: None,
    }
}

fn length_unit_id() -> egui::Id {
    egui::Id::unique("omp_geom_length_unit")
}

/// The display unit for lengths in Geometry (millimetres until another one is chosen, as in CAD) and
/// its factor from metres.
pub(in crate::app) fn length_unit(ctx: &egui::Context) -> (String, f64) {
    let unit = ctx.data_mut(|d| d.get_persisted::<String>(length_unit_id())).unwrap_or_else(|| "mm".into());
    match omp::units::convert(1.0, "m", &unit) {
        Some(k) => (unit, k),
        None => ("m".into(), 1.0),
    }
}

/// Chooser of the display unit for lengths in Geometry.
pub(in crate::app) fn length_unit_selector(ui: &mut egui::Ui, id_salt: impl std::hash::Hash + std::fmt::Debug) {
    let mut unit = length_unit(ui.ctx()).0;
    if crate::app::props::unit_selector(ui, id_salt, "m", &mut unit) {
        ui.ctx().data_mut(|d| d.insert_persisted(length_unit_id(), unit));
    }
}

/// A length stored in metres, shown and edited in the Geometry display unit; the response says whether
/// it changed. `speed` is the drag step in metres.
pub(in crate::app) fn length_drag(
    ui: &mut egui::Ui,
    value: &mut f64,
    lo: f64,
    hi: f64,
    speed: f64,
    tip: &str,
) -> egui::Response {
    let (unit, k) = length_unit(ui.ctx());
    let mut shown = *value * k;
    let resp = crate::app::numfield::bounded_drag(ui, &mut shown, lo * k, hi * k, |dv| {
        dv.speed(speed * k).max_decimals(5).suffix(format!(" {unit}"))
    });
    let resp = if tip.is_empty() { resp } else { resp.on_hover_text(tip) };
    if resp.changed() {
        *value = shown / k;
    }
    resp
}

/// Shows the detached Geometry Editor window (respecting `OMP_EMBED_WINDOWS=1`).
pub fn geom_editor_window(
    ctx: &egui::Context,
    d: &mut Doc,
    open: &mut bool,
    render_state: Option<&RenderState>,
) {
    if !*open {
        d.geom_editor.cancel_jobs();
        d.geom_editor.interacting = false;
        if cad_workspace::persist_cad_doc(d) {
            d.touch();
            d.commit();
        }
        retain_cad_views(d, render_state);
        return;
    }
    if d.project.cad_documents.is_empty() && d.project.assemblies.iter().any(|a| a.solidcraft_json.is_some()) {
        let _ = omp::migrate::migrate(&mut d.project);
    }
    d.geom_editor.reconcile_selection(&d.project);
    let title = format!("Geometry — {}", d.title());
    let mut select_comp_id: Option<u32> = None;
    let mut discrete_commit = false;
    let mut changed = false;

    detach::native_window_custom_titlebar(ctx, "geom_editor", &title, [1240.0, 760.0], open, |ui| {
        // When SolidCraft owns undo/redo, it handles Cmd/Ctrl+Z and Cmd/Ctrl+Y natively.
        if !d.cad_owns_undo() && !ui.ctx().egui_wants_keyboard_input() {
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
                d.redo_last();
            } else if u {
                d.undo_last();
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

        let out = editor_contents_impl(ui, d, render_state, false, InspectorPage::None, None);
        changed = out.changed;
        discrete_commit = out.discrete_commit;
        select_comp_id = out.select_comp;

        let ptr_down = ui.input(|i| i.pointer.any_down());
        let typing =
            ui.ctx().egui_wants_keyboard_input() && (out.changed || d.edit_at.elapsed() < Duration::from_millis(900));
        d.geom_editor.interacting = ptr_down || typing;
    });

    if !*open {
        d.geom_editor.cancel_jobs();
        d.geom_editor.interacting = false;
    }

    if changed {
        sync_geometries(&mut d.project);
        let cut = prune_dangling_geom_connections(&mut d.project);
        report_removed_interface(ctx, d, cut);
        d.touch();
        if discrete_commit {
            d.commit();
        }
    }
    if let Some(cid) = select_comp_id {
        d.canvas.selected = Some(Selection::Comp(cid));
        d.view = View::Map;
    }
    retain_cad_views(d, render_state);
}

const GEOM_BAR_H: f32 = 30.0;
const GEOM_STAGE_STRIP_H: f32 = 30.0;
const MAC: bool = cfg!(target_os = "macos");
const MAC_PAD: f32 = 76.0;

fn titlebar_window_button(ui: &mut egui::Ui, danger: bool, tip: &str, icon: Icon) -> egui::Response {
    let dark = ui.visuals().dark_mode;
    let (rect, resp) = ui.allocate_exact_size(vec2(46.0, GEOM_BAR_H), Sense::click());
    let hov = resp.hovered();
    let err_bg = theme::solid_error_bg(dark);
    if hov {
        let bg = if danger { err_bg } else { theme::hover_fill(dark) };
        ui.painter().rect_filled(rect, 0.0, bg);
    }
    let col = if hov && danger { theme::on_solid(err_bg) } else { theme::ink_primary(dark) };
    icons::paint(ui.painter(), Rect::from_center_size(rect.center(), Vec2::splat(16.0)), icon, col);
    resp.on_hover_text(tip)
}

fn resolve_material_tint(materials: &[omp::materials::MaterialDef], mat_id: &str) -> Color32 {
    let app = omp::materials::resolve_appearance(materials, mat_id);
    let alpha = ((app.opacity.clamp(0.05, 1.0) * 255.0).round() as u8).min(app.color[3].max(13));
    Color32::from_rgba_unmultiplied(app.color[0], app.color[1], app.color[2], alpha)
}

fn asset_material_color(project: &Project, asset: &GeometryAsset) -> Option<Color32> {
    if let Some(ref src) = asset.cad_source
        && let Some(doc) = project.cad_document(&src.doc_id)
    {
        let mat_id = match &src.target {
            omp::geom::CadSourceTarget::Body { name, .. } => doc.body_material(name),
            _ => doc.default_material_id.as_deref(),
        };
        if let Some(mid) = mat_id {
            return Some(resolve_material_tint(&project.materials, mid));
        }
    }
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

fn draw_detached_titlebar(ui: &mut egui::Ui, d: &mut Doc) {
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
            } else {
                right.add_space(8.0);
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

            let mut left = ui.new_child(UiBuilder::new().max_rect(bar).layout(Layout::left_to_right(Align::Center)));
            left.add_space(if native_chrome && MAC { MAC_PAD } else { 10.0 });
            left.label(RichText::new(format!("Geometry — {}", d.title())).small().strong());

            ui.painter().hline(
                bar.x_range(),
                bar.bottom() - 0.5,
                Stroke::new(1.0, theme::border_subtle(dark)),
            );
        });
}

/// Deferred user actions collected while painting `omp_geom_stage_strip` so the strip can be
/// rendered inside the embedded CAD editor's sub-ribbon slot without borrowing `embedded_cad`.
#[derive(Default)]
struct StageStripActions {
    switch_stage: Option<(GeomEditorStage, GeomSubView)>,
    switch_doc: Option<String>,
    select_asset: Option<u32>,
    convert_asset: Option<u32>,
    delete_cad_doc: Option<String>,
    delete_asset: Option<u32>,
    select_asm: Option<usize>,
    new_doc: bool,
    new_1d: bool,
    new_2d: bool,
    import_step: bool,
    import_file: bool,
    refine_face: Option<(String, String)>,
    assign_material: Option<(String, String, bool)>,
    create_interface: Option<(String, String)>,
    toggle_model_preview: bool,
}

const WS_SWITCHER_W: f32 = 104.0;
const PART_SWITCHER_W: f32 = 104.0;

#[derive(Clone, Copy, Default)]
struct SwitcherPopupState {
    open: bool,
    anchor: Option<Rect>,
    opened_frame: u64,
}

fn current_part_label(d: &Doc) -> String {
    let active_cad_id = cad_workspace::resolve_active_cad_doc_id(&d.geom_editor, &d.project);
    if d.geom_editor.view_target == GeomViewTarget::Assembly
        && let Some(a) = d.project.assemblies.get(d.geom_editor.cad.selected_asm)
    {
        format!("Assembly: {}", a.name)
    } else if matches!(
        d.geom_editor.stage,
        GeomEditorStage::InterfacesRegions | GeomEditorStage::MeshingInterfaces
    ) && let Some(aid) = d.geom_editor.selected_asset
        && let Some(g) = d.project.geometry(aid)
    {
        g.name.clone()
    } else if let Some(ref doc_id) = active_cad_id
        && let Some(doc) = d.project.cad_document(doc_id)
        && (d.geom_editor.embedded_doc_id.as_deref() == Some(doc_id.as_str())
            || d.geom_editor.selected_asset.is_none()
            || d.geom_editor
                .selected_asset
                .and_then(|id| d.project.geometry(id))
                .is_some_and(|g| g.cad_source.is_some()))
    {
        doc.name.clone()
    } else if let Some(aid) = d.geom_editor.selected_asset
        && let Some(g) = d.project.geometry(aid)
    {
        g.name.clone()
    } else {
        "New design".to_string()
    }
}

fn active_status_remaining(d: &Doc) -> Option<Duration> {
    let cad_ui = &d.geom_editor.cad_ui;
    let long = matches!(cad_ui.status_severity, Severity::Warn | Severity::Error);
    let shown_for = Duration::from_secs(if long { 30 } else { 8 });
    cad_ui.status_at.and_then(|t| shown_for.checked_sub(t.elapsed()))
}

/// The current message as a card over the bottom of `area`, so that the viewport keeps its size.
/// Returns true when the user asked to undo the change that the message reports.
fn draw_status_overlay(ctx: &egui::Context, d: &Doc, dark: bool, area: Rect) -> bool {
    let Some(left) = active_status_remaining(d) else { return false };
    let mut undo = false;
    let cad_ui = &d.geom_editor.cad_ui;
    let (icon, col) = match cad_ui.status_severity {
        Severity::Info => (ic::INFO, theme::ink_secondary(dark)),
        Severity::Success => (ic::CHECK, theme::success(dark)),
        Severity::Warn => (ic::WARNING, theme::warn(dark)),
        Severity::Error => (ic::ERROR, theme::error(dark)),
    };
    egui::Area::new(egui::Id::unique("omp_geom_status"))
        .order(egui::Order::Foreground)
        .pivot(egui::Align2::CENTER_BOTTOM)
        .fixed_pos(egui::pos2(area.center().x, area.bottom() - 40.0))
        .show(ctx, |ui| {
            egui::Frame::NONE
                .fill(theme::scrim_fill(dark))
                .stroke(Stroke::new(1.0, col.gamma_multiply(0.6)))
                .corner_radius(theme::r_md())
                .inner_margin(egui::Margin::symmetric(10, 6))
                .show(ui, |ui| {
                    ui.set_max_width((area.width() - 32.0).clamp(160.0, 520.0));
                    ui.horizontal_top(|ui| {
                        icons::show(ui, icon, 14.0, col);
                        ui.add(egui::Label::new(RichText::new(&cad_ui.status_msg).small()).wrap());
                        undo = cad_ui.status_undo && ui.button("Undo").clicked();
                    });
                });
        });
    ctx.request_repaint_after(left);
    undo
}

fn needs_contextual_strip(d: &Doc) -> bool {
    !d.geom_editor.last_selection.faces.is_empty()
}

/// Paints a tall ribbon switcher block matching SolidCraft's Workspace switcher (icon + bold
/// truncated title + muted caption with dropdown chevron).
#[allow(clippy::too_many_arguments)]
fn draw_geom_switcher_button(
    ui: &mut egui::Ui,
    id: egui::Id,
    rect: Rect,
    icon: Icon,
    name: &str,
    caption: &str,
    tip: &str,
    is_primary: bool,
    open: bool,
    dark: bool,
) -> egui::Response {
    let resp = ui
        .interact(rect, id, Sense::click())
        .on_hover_cursor(egui::CursorIcon::PointingHand)
        .on_hover_text(tip);
    let p = ui.painter();
    if resp.hovered() || open {
        p.rect_filled(rect, 0.0, theme::hover_fill(dark));
    }
    if is_primary {
        let accent_bar = Rect::from_min_size(rect.left_top(), vec2(rect.width(), 3.0));
        p.rect_filled(accent_bar, 0.0, theme::accent(dark));
    }
    p.vline(rect.right(), rect.y_range(), Stroke::new(1.0, theme::border_subtle(dark)));

    if rect.height() < 50.0 {
        // compact ribbon: icon and name on one line
        let text = format!("{} \u{25be}", name.replace('\n', " "));
        let mut job = egui::text::LayoutJob::simple_singleline(text, theme::font_medium(11.0), theme::ink_primary(dark));
        job.wrap = egui::text::TextWrapping::truncate_at_width((rect.width() - 30.0).max(20.0));
        let g = p.layout_job(job);
        let x0 = rect.center().x - (g.size().x + 18.0) * 0.5;
        let icon_rect = Rect::from_center_size(egui::pos2(x0 + 7.0, rect.center().y), Vec2::splat(14.0));
        let col = if is_primary { theme::accent(dark) } else { theme::ink_primary(dark) };
        icons::paint_duotone(p, icon_rect, icon, col);
        p.galley(egui::pos2(x0 + 18.0, rect.center().y - g.size().y * 0.5), g, theme::ink_primary(dark));
        return resp;
    }

    let multiline = name.contains('\n');
    // offsets from the top of the 72 pt row: icon, name line(s), caption
    let icon_cy = rect.top() + if multiline { 14.0 } else { 20.0 };
    let icon_sz = if multiline { 20.0 } else { 24.0 };
    let caption_cy = rect.top() + if multiline { 62.0 } else { 60.0 };
    let icon_rect = Rect::from_center_size(egui::pos2(rect.center().x, icon_cy), Vec2::splat(icon_sz));
    let icon_col = if is_primary { theme::accent(dark) } else { theme::ink_primary(dark) };
    icons::paint_duotone(p, icon_rect, icon, icon_col);

    let name_room = (rect.width() - 10.0).max(20.0);
    if multiline {
        let mut lines = name.split('\n');
        let l1 = lines.next().unwrap_or("");
        let l2 = lines.next().unwrap_or("");
        for (line, cy) in [(l1, rect.top() + 33.0), (l2, rect.top() + 47.0)] {
            let mut job = egui::text::LayoutJob::simple_singleline(
                line.to_string(),
                theme::font_semibold(11.5),
                theme::ink_primary(dark),
            );
            job.wrap = egui::text::TextWrapping::truncate_at_width(name_room);
            let g = p.layout_job(job);
            p.galley(
                egui::pos2(rect.center().x - g.size().x * 0.5, cy - g.size().y * 0.5),
                g,
                theme::ink_primary(dark),
            );
        }
    } else {
        let mut name_job = egui::text::LayoutJob::simple_singleline(
            name.to_string(),
            theme::font_semibold(12.5),
            theme::ink_primary(dark),
        );
        name_job.wrap = egui::text::TextWrapping::truncate_at_width(name_room);
        let name_g = p.layout_job(name_job);
        p.galley(
            egui::pos2(rect.center().x - name_g.size().x * 0.5, rect.top() + 43.0 - name_g.size().y * 0.5),
            name_g,
            theme::ink_primary(dark),
        );
    }

    let cap_room = (rect.width() - 24.0).max(20.0);
    let mut cap_job = egui::text::LayoutJob::simple_singleline(
        caption.to_string(),
        egui::FontId::proportional(11.0),
        theme::ink_muted(dark),
    );
    cap_job.wrap = egui::text::TextWrapping::truncate_at_width(cap_room);
    let cap_g = p.layout_job(cap_job);
    let cap_x = rect.center().x - (cap_g.size().x + 12.0) * 0.5;
    let cap_y = caption_cy - cap_g.size().y * 0.5;
    let cap_w = cap_g.size().x;
    p.galley(egui::pos2(cap_x, cap_y), cap_g, theme::ink_muted(dark));
    let chev_rect = Rect::from_center_size(egui::pos2(cap_x + cap_w + 7.0, caption_cy + 0.5), Vec2::splat(10.0));
    icons::paint(p, chev_rect, ic::CHEVRON_DOWN, theme::ink_muted(dark));

    resp
}

fn draw_workspace_switcher_menu_contents(
    ui: &mut egui::Ui,
    d: &Doc,
    dark: bool,
    actions: &mut StageStripActions,
) -> bool {
    let mut close = false;
    ui.set_min_width(276.0);
    ui.set_max_width(320.0);
    ui.label(RichText::new("Workspace").small().strong().color(theme::ink_muted(dark)));
    ui.separator();
    for (stage, icon, label, sub, desc, tabs) in [
        (
            GeomEditorStage::SketchCad,
            ic::CUBE,
            "Design",
            GeomSubView::Cad,
            "Parametric 3D CAD and sketching",
            "Model · Surface · Assemble · Insert · Inspect",
        ),
        (
            GeomEditorStage::AssemblyMaterials,
            ic::SETTINGS,
            "Physics setup",
            GeomSubView::Assembly,
            "Materials, physics roles, CAD joints, simulation prep and model conversion",
            "Assign · Mates · Prepare · Model · Exchange",
        ),
        (
            GeomEditorStage::InterfacesRegions,
            ic::LINK,
            "Interfaces and regions",
            GeomSubView::Interfaces,
            "Named boundary interfaces, geometry regions, and face/edge/point selection",
            "Interfaces · Regions · View · Exchange",
        ),
        (
            GeomEditorStage::MeshingInterfaces,
            ic::MESH,
            "Mesh",
            GeomSubView::Mesh,
            "Finite-element mesh generation, sizing, refinement, and quality diagnostics",
            "Mesh · Check · Exchange",
        ),
    ] {
        let sel = d.geom_editor.stage == stage;
        let bg_idx = ui.painter().add(egui::Shape::Noop);
        let frame_resp = egui::Frame::new()
            .fill(Color32::TRANSPARENT)
            .corner_radius(theme::r_sm())
            .inner_margin(egui::Margin::symmetric(8, 6))
            .show(ui, |ui| {
                ui.set_min_width(ui.available_width());
                ui.horizontal(|ui| {
                    let ic_col = if sel { theme::accent(dark) } else { theme::ink_secondary(dark) };
                    icons::show(ui, icon, 18.0, ic_col);
                    ui.vertical(|ui| {
                        ui.horizontal(|ui| {
                            ui.label(theme::semibold(label).size(12.5).color(theme::ink_primary(dark)));
                            if sel {
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    egui::Frame::new()
                                        .fill(theme::accent(dark).gamma_multiply(0.22))
                                        .corner_radius(3)
                                        .inner_margin(egui::Margin::symmetric(5, 1))
                                        .show(ui, |ui| {
                                            ui.label(RichText::new("Current").size(theme::FONT_MIN).color(theme::accent(dark)));
                                        });
                                });
                            }
                        });
                        ui.label(RichText::new(desc).size(11.0).color(theme::ink_secondary(dark)));
                        ui.label(RichText::new(tabs).size(theme::FONT_MIN).color(theme::ink_muted(dark)));
                    });
                });
            });
        let row_rect = frame_resp.response.rect;
        let resp = ui
            .interact(row_rect, ui.make_persistent_id(("ws_row", label)), Sense::click())
            .on_hover_cursor(egui::CursorIcon::PointingHand);
        let row_fill = if sel {
            theme::accent(dark).gamma_multiply(if dark { 0.16 } else { 0.10 })
        } else if resp.hovered() {
            theme::hover_fill(dark)
        } else {
            Color32::TRANSPARENT
        };
        if row_fill != Color32::TRANSPARENT {
            ui.painter().set(
                bg_idx,
                egui::Shape::rect_filled(row_rect, egui::CornerRadius::same(theme::r_sm()), row_fill),
            );
        }
        if resp.clicked() {
            if !sel {
                actions.switch_stage = Some((stage, sub));
            }
            close = true;
        }
    }
    close
}

fn draw_part_switcher_popup(
    ctx: &egui::Context,
    id: egui::Id,
    d: &Doc,
    dark: bool,
    state: &mut SwitcherPopupState,
    actions: &mut StageStripActions,
) {
    if !state.open {
        return;
    }
    let Some(anchor) = state.anchor else {
        state.open = false;
        return;
    };
    let mut should_close = ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape));
    let area_resp = egui::Area::new(id)
        .order(egui::Order::Foreground)
        .fixed_pos(anchor.left_bottom())
        .constrain(true)
        .show(ctx, |ui| {
            egui::Frame::popup(ui.style())
                .fill(theme::popover_fill(dark))
                .stroke(Stroke::new(1.0, theme::popover_stroke(dark)))
                .corner_radius(theme::r_md())
                .inner_margin(egui::Margin::same(8))
                .show(ui, |ui| {
                    if draw_doc_switcher_menu_contents(ui, d, dark, actions) {
                        should_close = true;
                    }
                });
        });
    let cur_frame = ctx.cumulative_pass_nr();
    if !should_close && cur_frame > state.opened_frame {
        let clicked_outside = ctx.input(|i| {
            i.pointer.any_pressed()
                && i.pointer.interact_pos().is_some_and(|p| !area_resp.response.rect.contains(p) && !anchor.contains(p))
        });
        if clicked_outside {
            should_close = true;
        }
    }
    if should_close {
        state.open = false;
    }
}

/// Unified Geometry ribbon for Physics setup, Mesh, and legacy feature-based Design fallback:
/// places the Workspace switcher and Part switcher in the exact same positions as SolidCraft's
/// Design ribbon, followed by the stage's command groups.
fn draw_geometry_ribbon(
    ui: &mut egui::Ui,
    d: &mut Doc,
    inspector: InspectorPage,
    ribbon_actions: Option<&mut Vec<RibbonAction>>,
) -> StageStripActions {
    let dark = ui.visuals().dark_mode;
    let mut actions = StageStripActions::default();
    let part_label = current_part_label(d);
    let (ws_icon, ws_label) = match d.geom_editor.stage {
        GeomEditorStage::SketchCad => (ic::CUBE, "Design"),
        GeomEditorStage::AssemblyMaterials => (ic::SETTINGS, "Physics setup"),
        GeomEditorStage::InterfacesRegions => (ic::LINK, "Interfaces\nand regions"),
        GeomEditorStage::MeshingInterfaces => (ic::MESH, "Mesh"),
    };

    let ws_popup_id = egui::Id::unique(("omp_geom_ws_popup", d.id));
    let part_popup_id = egui::Id::unique(("omp_geom_part_popup", d.id));
    let mut ws_state = ui.ctx().data(|m| m.get_temp::<SwitcherPopupState>(ws_popup_id).unwrap_or_default());
    let mut part_state = ui.ctx().data(|m| m.get_temp::<SwitcherPopupState>(part_popup_id).unwrap_or_default());

    // The ribbon leaves its groups area for the switchers and the stage tools. The detached window has no
    // ribbon of its own (no `ribbon_actions`) and makes room here.
    let host = if ribbon_actions.is_some() {
        ui.ctx().data(|m| m.get_temp::<Rect>(egui::Id::unique(ribbon::GEOM_GROUPS_RECT)))
    } else {
        let panel = egui::Panel::top("omp_geom_ribbon")
            .exact_size(theme::ribbon_groups_h())
            .show_separator_line(false)
            .frame(egui::Frame::new().fill(theme::panel_fill(dark)));
        Some(panel.show(ui, |ui| ui.max_rect()).inner)
    };
    if let Some(full) = host {
        let mut row = ui.new_child(egui::UiBuilder::new().max_rect(full));
        row.set_clip_rect(full);
        let ui = &mut row;
        let ws_rect = Rect::from_min_size(full.min, vec2(WS_SWITCHER_W, full.height()));
        let part_rect = Rect::from_min_size(egui::pos2(ws_rect.right(), full.top()), vec2(PART_SWITCHER_W, full.height()));
        let grp_rect = Rect::from_min_max(egui::pos2(part_rect.right(), full.top()), egui::pos2(full.right(), full.bottom()));

        let ws_resp = draw_geom_switcher_button(
            ui,
            egui::Id::unique(("omp_geom_ws_btn", d.id)),
            ws_rect,
            ws_icon,
            ws_label,
            "Workspace",
            "Switch Geometry workspace (Design, Physics setup, Interfaces and regions, Mesh)",
            true,
            ws_state.open,
            dark,
        );
        if ws_resp.clicked() {
            ws_state.open = !ws_state.open;
            ws_state.anchor = Some(ws_rect);
            ws_state.opened_frame = ui.ctx().cumulative_pass_nr();
            part_state.open = false;
        }

        let part_resp = draw_geom_switcher_button(
            ui,
            egui::Id::unique(("omp_geom_part_btn", d.id)),
            part_rect,
            ic::CUBE,
            &part_label,
            "Part",
            "Switch active CAD document, geometry part, or import a file",
            false,
            part_state.open,
            dark,
        );
        if part_resp.clicked() {
            part_state.open = !part_state.open;
            part_state.anchor = Some(part_rect);
            part_state.opened_frame = ui.ctx().cumulative_pass_nr();
            ws_state.open = false;
        }

        if let Some(r_acts) = ribbon_actions
            && grp_rect.width() > 24.0
            && theme::prefs().ribbon != theme::RibbonMode::TabsOnly
        {
            ribbon::draw_geometry_groups(ui, grp_rect, d, inspector, dark, r_acts);
        }
    }

    // Workspace dropdown popup
    if ws_state.open
        && let Some(anchor) = ws_state.anchor
    {
        let mut should_close = ui.ctx().input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape));
        let area_resp = egui::Area::new(ws_popup_id.with("area"))
            .order(egui::Order::Foreground)
            .fixed_pos(anchor.left_bottom())
            .constrain(true)
            .show(ui.ctx(), |ui| {
                egui::Frame::popup(ui.style())
                    .fill(theme::popover_fill(dark))
                    .stroke(Stroke::new(1.0, theme::popover_stroke(dark)))
                    .corner_radius(theme::r_md())
                    .inner_margin(egui::Margin::same(8))
                    .show(ui, |ui| {
                        if draw_workspace_switcher_menu_contents(ui, d, dark, &mut actions) {
                            should_close = true;
                        }
                    });
            });
        let cur_frame = ui.ctx().cumulative_pass_nr();
        if !should_close && cur_frame > ws_state.opened_frame {
            let clicked_outside = ui.ctx().input(|i| {
                i.pointer.any_pressed()
                    && i.pointer.interact_pos().is_some_and(|p| !area_resp.response.rect.contains(p) && !anchor.contains(p))
            });
            if clicked_outside {
                should_close = true;
            }
        }
        if should_close {
            ws_state.open = false;
        }
    }

    draw_part_switcher_popup(ui.ctx(), part_popup_id.with("area"), d, dark, &mut part_state, &mut actions);
    ui.ctx().data_mut(|m| {
        m.insert_temp(ws_popup_id, ws_state);
        m.insert_temp(part_popup_id, part_state);
    });

    actions
}

/// Transient ~30 px contextual strip shown ONLY when a face is selected (face quick actions) or
/// a brief status message is displayed. Workspace and Part selection now live in the main ribbon.
fn draw_contextual_strip_ui(ui: &mut egui::Ui, d: &mut Doc) -> StageStripActions {
    let dark = ui.visuals().dark_mode;
    let fill = theme::panel_alt_fill(dark);
    let border = theme::border_subtle(dark);
    let mut actions = StageStripActions::default();

    egui::Panel::top("omp_geom_stage_strip")
        .exact_size(GEOM_STAGE_STRIP_H)
        .frame(egui::Frame::new().fill(fill).inner_margin(egui::Margin::symmetric(8, 2)))
        .show_separator_line(false)
        .show(ui, |ui| {
            let full = ui.max_rect();
            ui.painter().hline(full.x_range(), full.bottom() - 0.5, Stroke::new(1.0, border));

            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 6.0;

                // Right: Contextual face quick actions
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    if let Some((body_name, face_name)) = d.geom_editor.last_selection.faces.first().cloned() {
                        draw_face_quick_actions(ui, d, &body_name, &face_name, dark, &mut actions);
                    }
                });
            });
        });

    actions
}

fn apply_stage_strip_actions(
    ctx: &egui::Context,
    d: &mut Doc,
    render_state: Option<&RenderState>,
    actions: StageStripActions,
    out: &mut EditorOut,
) {
    let mut strip_dc = false;

    if let Some((stage, sub)) = actions.switch_stage {
        if d.geom_editor.stage == GeomEditorStage::SketchCad {
            if cad_workspace::persist_cad_doc(d) {
                out.changed = true;
                strip_dc = true;
            }
            retain_cad_views(d, render_state);
        }
        d.geom_editor.stage = stage;
        d.geom_sub = sub;
        ctx.request_repaint();
    }
    if let Some(doc_id) = actions.switch_doc {
        let Doc { project, geom_editor, .. } = d;
        if cad_workspace::switch_cad_document(geom_editor, project, &doc_id, render_state) {
            out.changed = true;
            strip_dc = true;
        }
        geom_editor.view_target = GeomViewTarget::Asset;
        geom_editor.fit_requested = true;
    }
    if let Some(aid) = actions.select_asset {
        let cad_doc = d.project.geometry(aid).and_then(|g| g.cad_source.as_ref()).map(|s| s.doc_id.clone());
        d.geom_editor.select_asset(&d.project, aid);
        d.geom_editor.fit_requested = true;
        if let Some(doc_id) = cad_doc {
            let Doc { project, geom_editor, .. } = d;
            cad_workspace::switch_cad_document(geom_editor, project, &doc_id, render_state);
        }
    }
    if let Some(doc_id) = actions.delete_cad_doc
        && let Some(doc) = d.project.cad_document(&doc_id)
    {
        let name = doc.name.clone();
        let linked_geoms: Vec<u32> = d
            .project
            .geometries
            .iter()
            .filter(|g| g.cad_source.as_ref().is_some_and(|s| s.doc_id == doc_id))
            .map(|g| g.id)
            .collect();
        let mut bound_comps = 0usize;
        let mut conn_count = 0usize;
        for &aid in &linked_geoms {
            let usage = d.project.geometry_usage(aid);
            bound_comps += usage.components.len();
            conn_count += usage.connection_count;
        }
        d.geom_editor.pending_cad_delete = Some(PendingCadDeleteModal {
            doc_id,
            name,
            linked_geoms,
            bound_comps,
            conn_count,
        });
    }
    if let Some(aid) = actions.delete_asset
        && let Some(asset) = d.project.geometry(aid)
    {
        let name = asset.name.clone();
        let usage = d.project.geometry_usage(aid);
        d.geom_editor.pending_delete = Some(PendingDeleteModal { asset_id: aid, name, usage });
    }
    if let Some(aid) = actions.convert_asset {
        let Doc { project, geom_editor, .. } = d;
        match cad_workspace::convert_legacy_asset_to_cad(geom_editor, project, aid, render_state) {
            Ok(_) => {
                out.changed = true;
                strip_dc = true;
            }
            Err(e) => geom_editor.cad_ui.set_status(format!("Not opened in CAD: {e}"), Severity::Error),
        }
    }
    if let Some(ai) = actions.select_asm {
        d.geom_editor.cad.selected_asm = ai;
        d.geom_editor.view_target = GeomViewTarget::Assembly;
        d.geom_editor.stage = GeomEditorStage::AssemblyMaterials;
        d.geom_sub = GeomSubView::Assembly;
        d.geom_editor.view3d.fitted = false;
    }
    if actions.new_doc {
        let Doc { project, geom_editor, .. } = d;
        cad_workspace::create_new_cad_document(geom_editor, project, render_state);
        geom_editor.stage = GeomEditorStage::SketchCad;
        d.geom_sub = GeomSubView::Cad;
        out.changed = true;
        strip_dc = true;
    }
    if actions.new_1d {
        let name = d.project.unique_geometry_name("Curve 1D");
        let asset = GeometryAsset {
            id: 1,
            name,
            dim: GeomDim::D1,
            mesh_spec: Some(default_mesh_spec(GeomDim::D1)),
            ..GeometryAsset::default()
        };
        add_and_select_asset(&mut d.project, &mut d.geom_editor, asset);
        d.geom_editor.cad_feature_inspector_open = true;
        d.geom_editor.stage = GeomEditorStage::SketchCad;
        d.geom_sub = GeomSubView::Cad;
        out.changed = true;
        strip_dc = true;
    }
    if actions.new_2d {
        let name = d.project.unique_geometry_name("Profile 2D");
        let asset = GeometryAsset {
            id: 1,
            name,
            dim: GeomDim::D2,
            mesh_spec: Some(default_mesh_spec(GeomDim::D2)),
            ..GeometryAsset::default()
        };
        add_and_select_asset(&mut d.project, &mut d.geom_editor, asset);
        d.geom_editor.cad_feature_inspector_open = true;
        d.geom_editor.stage = GeomEditorStage::SketchCad;
        d.geom_sub = GeomSubView::Cad;
        out.changed = true;
        strip_dc = true;
    }
    if actions.import_step || actions.import_file {
        let (ch, dc) = trigger_unified_import_dialog(ctx, &mut d.project, &mut d.geom_editor, render_state);
        out.changed |= ch;
        strip_dc |= dc;
    }
    if let Some((body_name, face_name)) = actions.refine_face
        && cad_workspace::refine_mesh_for_face(d, &body_name, &face_name)
    {
        out.changed = true;
        strip_dc = true;
    }
    if let Some((body_name, mid, adopt)) = actions.assign_material {
        let Doc { project, geom_editor, .. } = d;
        if cad_workspace::assign_material_to_body(geom_editor, project, &body_name, &mid, adopt) {
            out.changed = true;
            strip_dc = true;
        }
    }
    if let Some((body_name, face_name)) = actions.create_interface {
        let Doc { project, geom_editor, .. } = d;
        if cad_workspace::create_interface_for_face(geom_editor, project, &body_name, &face_name).is_some() {
            out.changed = true;
            strip_dc = true;
        }
    }
    if actions.toggle_model_preview {
        d.geom_editor.show_model_preview = !d.geom_editor.show_model_preview;
        if d.geom_editor.show_model_preview {
            d.ensure_preview();
        }
    }

    if strip_dc {
        out.discrete_commit = true;
        if d.geom_editor.stage == GeomEditorStage::SketchCad
            && d.geom_editor.embedded_cad.as_ref().is_some_and(|e| e.has_wgpu())
        {
            d.geom_editor.cad_ui.model_edits += 1;
            d.geom_editor.cad_ui.model_undone = 0;
        }
    }
}

fn draw_doc_switcher_menu_contents(
    ui: &mut egui::Ui,
    d: &Doc,
    dark: bool,
    actions: &mut StageStripActions,
) -> bool {
    let active_cad_id = cad_workspace::resolve_active_cad_doc_id(&d.geom_editor, &d.project);
    let mut close = false;

    ui.set_min_width(250.0);
    ui.set_max_width(320.0);

    // 1. Native SolidCraft CAD documents (sorted alphabetically)
    let mut cad_docs: Vec<(String, String)> =
        d.project.cad_documents.iter().map(|c| (c.id.clone(), c.name.clone())).collect();
    cad_docs.sort_by(|a, b| a.1.to_lowercase().cmp(&b.1.to_lowercase()).then_with(|| a.0.cmp(&b.0)));

    ui.label(RichText::new("CAD documents").small().strong().color(theme::ink_muted(dark)));
    if cad_docs.is_empty() {
        ui.label(RichText::new("None yet").small().weak());
    } else {
        for (id, name) in &cad_docs {
            let sel = active_cad_id.as_deref() == Some(id.as_str())
                && d.geom_editor.view_target == GeomViewTarget::Asset;
            ui.horizontal(|ui| {
                if ui.selectable_label(sel, name).clicked() {
                    actions.switch_doc = Some(id.clone());
                    close = true;
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if icons::tool_button(ui, ic::TRASH, 12.0, "Delete CAD document").clicked() {
                        actions.delete_cad_doc = Some(id.clone());
                        close = true;
                    }
                });
            });
        }
    }

    // 2. Geometries of the designs that have several; the only one of a design comes with the design
    let shows = |doc: &str| {
        d.project.geometries.iter().filter(|g| g.cad_source.as_ref().is_some_and(|s| s.doc_id == doc)).count()
    };
    let mut cad_assets: Vec<(u32, String, GeomDim)> = d
        .project
        .geometries
        .iter()
        .filter(|g| g.cad_source.as_ref().is_some_and(|s| shows(&s.doc_id) > 1))
        .map(|g| (g.id, g.name.clone(), g.dim))
        .collect();
    cad_assets.sort_by(|a, b| a.1.to_lowercase().cmp(&b.1.to_lowercase()).then_with(|| a.0.cmp(&b.0)));
    if !cad_assets.is_empty() {
        ui.separator();
        ui.label(RichText::new("From CAD").small().strong().color(theme::ink_muted(dark)));
        for (aid, name, dim) in &cad_assets {
            let (tag, col) = theme::dim_badge(*dim, dark);
            let sel = d.geom_editor.selected_asset == Some(*aid)
                && d.geom_editor.view_target == GeomViewTarget::Asset;
            ui.horizontal(|ui| {
                ui.label(RichText::new(tag).monospace().small().color(col));
                if ui.selectable_label(sel, name).clicked() {
                    actions.select_asset = Some(*aid);
                    close = true;
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if icons::tool_button(ui, ic::TRASH, 12.0, "Delete geometry asset").clicked() {
                        actions.delete_asset = Some(*aid);
                        close = true;
                    }
                });
            });
        }
    }

    // 3. Legacy GeometryAssets without cad_source (with inline Convert to CAD button!)
    let mut legacy_assets: Vec<(u32, String, GeomDim)> = d
        .project
        .geometries
        .iter()
        .filter(|g| g.cad_source.is_none())
        .map(|g| (g.id, g.name.clone(), g.dim))
        .collect();
    legacy_assets.sort_by(|a, b| a.1.to_lowercase().cmp(&b.1.to_lowercase()).then_with(|| a.0.cmp(&b.0)));
    if !legacy_assets.is_empty() {
        ui.separator();
        ui.label(RichText::new("Geometries made from features").small().strong().color(theme::ink_muted(dark)));
        for (aid, name, dim) in &legacy_assets {
            let (tag, col) = theme::dim_badge(*dim, dark);
            let sel = d.geom_editor.selected_asset == Some(*aid)
                && d.geom_editor.embedded_doc_id.is_none()
                && d.geom_editor.view_target == GeomViewTarget::Asset;
            ui.horizontal(|ui| {
                ui.label(RichText::new(tag).monospace().small().color(col));
                if ui.selectable_label(sel, name).clicked() {
                    actions.select_asset = Some(*aid);
                    close = true;
                }
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    if icons::tool_button(ui, ic::TRASH, 12.0, "Delete geometry asset").clicked() {
                        actions.delete_asset = Some(*aid);
                        close = true;
                    }
                    if ui
                        .add_enabled(*dim != GeomDim::D1, egui::Button::new("Edit in CAD").small())
                        .on_hover_text("Turn the features of this geometry into a CAD design. The model keeps using the same geometry.")
                        .clicked()
                    {
                        actions.convert_asset = Some(*aid);
                        close = true;
                    }
                });
            });
        }
    }

    // 4. Legacy AssemblyAssets if any
    if !d.project.assemblies.is_empty() {
        ui.separator();
        ui.label(RichText::new("Imported assemblies").small().strong().color(theme::ink_muted(dark)));
        for (i, asm) in d.project.assemblies.iter().enumerate() {
            let sel = d.geom_editor.view_target == GeomViewTarget::Assembly && d.geom_editor.cad.selected_asm == i;
            if ui.selectable_label(sel, &asm.name).clicked() {
                actions.select_asm = Some(i);
                close = true;
            }
        }
    }

    ui.separator();
    if ui.add(icons::button(ic::PLUS, "New CAD document")).clicked() {
        actions.new_doc = true;
        close = true;
    }
    if ui.add(icons::button(ic::PLUS, "New 1D geometry")).clicked() {
        actions.new_1d = true;
        close = true;
    }
    if ui.add(icons::button(ic::PLUS, "New 2D geometry")).clicked() {
        actions.new_2d = true;
        close = true;
    }
    if ui.add(icons::button(ic::IMPORT, "Import CAD file…")).clicked() {
        actions.import_step = true;
        close = true;
    }
    if ui
        .add(icons::button(ic::IMPORT, "Import as geometry…"))
        .on_hover_text("A geometry without a CAD design: BREP, STL, OBJ, PLY, DXF, Gmsh .msh, Abaqus .inp, Nastran .bdf or CSV points")
        .clicked()
    {
        actions.import_file = true;
        close = true;
    }

    close
}

/// Contextual quick actions shown at the right end of the Geometry stage strip whenever
/// a face is selected in `EmbeddedCadEditor::selection()` or in Physics setup / Mesh.
fn draw_face_quick_actions(
    ui: &mut egui::Ui,
    d: &mut Doc,
    body_name: &str,
    face_name: &str,
    dark: bool,
    actions: &mut StageStripActions,
) {
    // Note: laid out right-to-left, so add buttons in reverse visual order.
    if ui
        .add(egui::Button::new(RichText::new("Refine mesh here").small()))
        .on_hover_text("Use smaller elements at this face, and show the mesh")
        .clicked()
    {
        actions.refine_face = Some((body_name.to_string(), face_name.to_string()));
    }

    let mat_rows: Vec<CachedMaterialRow> = cad_workspace::cached_material_rows(
        &d.project,
        &mut d.geom_editor.cad_ui.mat_cache_key,
        &mut d.geom_editor.cad_ui.mat_cache,
    )
    .to_vec();
    let current = cad_workspace::resolve_active_cad_doc_id(&d.geom_editor, &d.project)
        .and_then(|id| d.project.cad_document(&id))
        .and_then(|doc| doc.body_material(body_name))
        .map(str::to_owned);
    let picked = assembly::material_menu(
        ui,
        "quick_face_mat",
        RichText::new("Assign material").small(),
        current.as_deref(),
        None,
        &mut d.geom_editor.cad_ui.material_filter,
        &mat_rows,
    );
    if let Some((mid, adopt)) = picked.and_then(|p| Some((p.id?, p.adopt))) {
        actions.assign_material = Some((body_name.to_string(), mid, adopt));
    }

    if ui
        .add(egui::Button::new(RichText::new("Create interface").small()))
        .on_hover_text(format!(
            "Name this face of '{body_name}' so that loads, supports and contacts can attach to it"
        ))
        .clicked()
    {
        actions.create_interface = Some((body_name.to_string(), face_name.to_string()));
    }

    ui.label(RichText::new(format!("Face of {body_name}")).small().color(theme::accent(dark)))
        .on_hover_text(format!("Name in CAD: {face_name}"));
}

fn editor_contents_impl(
    ui: &mut egui::Ui,
    d: &mut Doc,
    render_state: Option<&RenderState>,
    embedded: bool,
    inspector: InspectorPage,
    ribbon_actions: Option<&mut Vec<RibbonAction>>,
) -> EditorOut {
    let dark = ui.visuals().dark_mode;
    if d.geom_editor.last_synced_dark != Some(dark) {
        theme::sync_solidcraft(dark);
        d.geom_editor.last_synced_dark = Some(dark);
    }

    let mut out = EditorOut { changed: false, discrete_commit: false, select_comp: None, renames: Vec::new() };

    // Every message of the workspace is shown in one place, over the bottom of the view.
    if let Some((severity, msg)) = d.geom_editor.status.take() {
        d.geom_editor.cad_ui.set_status(msg, severity);
    }
    if draw_status_overlay(ui.ctx(), d, dark, ui.max_rect()) {
        d.undo_last();
        d.geom_editor.cad_ui.clear_status();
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

    // Poll async file import job
    if poll_import_job(ui.ctx(), d) {
        if d.geom_editor.watch.enabled {
            sync_stamps(&d.project, &mut d.geom_editor.watch);
        }
        out.changed = true;
        out.discrete_commit = true;
    }

    // Confirm delete modal (GeometryAsset or CadDocument)
    if show_delete_modal(ui.ctx(), &mut d.project, &mut d.geom_editor) {
        out.changed = true;
        out.discrete_commit = true;
    }

    // Unit-scale modal for unitless imported files (STL, OBJ, PLY, DXF, CSV)
    let (u_ch, u_dc) = show_unit_import_modal(ui.ctx(), &mut d.project, &mut d.geom_editor, render_state);
    out.changed |= u_ch;
    out.discrete_commit |= u_dc;

    // Detached titlebar (only when popped out)
    if !embedded {
        draw_detached_titlebar(ui, d);
    }

    // Track discrete project edits from file-watch / import / delete above before Design runs.
    if out.discrete_commit
        && d.geom_editor.stage == GeomEditorStage::SketchCad
        && d.geom_editor.embedded_cad.as_ref().is_some_and(|e| e.has_wgpu())
    {
        d.geom_editor.cad_ui.model_edits += 1;
        d.geom_editor.cad_ui.model_undone = 0;
    }

    // Render Export dialog
    let preview_vis = d.preview.as_ref().map(|p| p.visuals.as_slice()).unwrap_or(&[]);
    d.geom_editor.render_export.show_project_preview(ui.ctx(), &d.project, preview_vis, &d.geom_editor.view3d);

    // A geometry made from features is shown as it is until the user opens it in CAD.
    let is_legacy_design = d.geom_editor.stage == GeomEditorStage::SketchCad
        && d.geom_editor.view_target == GeomViewTarget::Asset
        && d.geom_editor.embedded_doc_id.is_none()
        && d.geom_editor
            .selected_asset
            .and_then(|id| d.project.geometry(id))
            .is_some_and(|g| g.cad_source.is_none());

    // ---- STAGE 1: Design (Native embedded SolidCraft SolveApp or software/empty fallback) ----
    if d.geom_editor.stage == GeomEditorStage::SketchCad && !is_legacy_design {
        let uses_sc_ribbon = cad_workspace::uses_embedded_cad_ribbon(d, render_state.is_some());
        let mut strip_actions = if !uses_sc_ribbon {
            draw_geometry_ribbon(ui, d, inspector, ribbon_actions)
        } else {
            StageStripActions::default()
        };
        let part_popup_id = egui::Id::unique(("omp_geom_design_part_popup", d.id));
        let mut part_state = ui.ctx().data(|m| m.get_temp::<SwitcherPopupState>(part_popup_id).unwrap_or_default());
        let part_label = current_part_label(d);
        let sub_h = if needs_contextual_strip(d) { GEOM_STAGE_STRIP_H } else { 0.0 };
        let (rendered, requested_stage, part_click) = cad_workspace::show_design_viewport(
            ui,
            d,
            render_state,
            &part_label,
            part_state.open,
            sub_h,
            |ui, d| {
                let ctx_acts = draw_contextual_strip_ui(ui, d);
                if ctx_acts.refine_face.is_some() {
                    strip_actions.refine_face = ctx_acts.refine_face;
                }
                if ctx_acts.assign_material.is_some() {
                    strip_actions.assign_material = ctx_acts.assign_material;
                }
                if ctx_acts.create_interface.is_some() {
                    strip_actions.create_interface = ctx_acts.create_interface;
                }
            },
            &mut out,
        );
        if let Some(anchor) = part_click {
            part_state.open = !part_state.open;
            part_state.anchor = Some(anchor);
            part_state.opened_frame = ui.ctx().cumulative_pass_nr();
        }
        draw_part_switcher_popup(ui.ctx(), part_popup_id.with("area"), d, dark, &mut part_state, &mut strip_actions);
        ui.ctx().data_mut(|m| m.insert_temp(part_popup_id, part_state));
        if let Some(req) = requested_stage {
            strip_actions.switch_stage = Some(req);
        }
        if !rendered {
            egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| {
                // Fallback when project has only legacy assemblies and no CadDocument / GeometryAssets
                let has_asms = !d.project.assemblies.is_empty();
                if has_asms {
                    if viewkit::empty_state_cta(
                        ui,
                        ic::CUBE,
                        "Imported assembly model",
                        "Set up materials and joints in Physics setup, or start a CAD document from the Part switcher.",
                        Some("Go to Physics setup"),
                    ) {
                        d.geom_editor.stage = GeomEditorStage::AssemblyMaterials;
                    }
                } else if viewkit::empty_state_cta(
                    ui,
                    ic::CUBE,
                    "No CAD document yet",
                    "Start one here, or import a CAD file from the Part switcher above.",
                    Some("New CAD document"),
                ) {
                    let id = egui::Id::unique("omp_cad_cmd");
                    ui.ctx().data_mut(|m| m.insert_temp(id, "geom.new_cad".to_string()));
                }
            });
        }
        apply_stage_strip_actions(ui.ctx(), d, render_state, strip_actions, &mut out);
        cad_workspace::show_cad_convert_modal(ui.ctx(), d, &mut out);
        show_assembly_convert_modal(ui.ctx(), d, &mut out);
        return out;
    }

    // Unified Geometry ribbon (Workspace | Part | stage tools) for Physics setup, Mesh, and
    // legacy feature-based Design preview — matching Design's ribbon position and switchers.
    let mut ribbon_stage_actions = draw_geometry_ribbon(ui, d, inspector, ribbon_actions);
    if needs_contextual_strip(d) {
        let ctx_acts = draw_contextual_strip_ui(ui, d);
        if ctx_acts.refine_face.is_some() {
            ribbon_stage_actions.refine_face = ctx_acts.refine_face;
        }
        if ctx_acts.assign_material.is_some() {
            ribbon_stage_actions.assign_material = ctx_acts.assign_material;
        }
        if ctx_acts.create_interface.is_some() {
            ribbon_stage_actions.create_interface = ctx_acts.create_interface;
        }
    }
    apply_stage_strip_actions(ui.ctx(), d, render_state, ribbon_stage_actions, &mut out);

    // Keep step aligned with the active dedicated stage
    match d.geom_editor.stage {
        GeomEditorStage::InterfacesRegions => {
            d.geom_editor.step = GeomStep::Setup;
            d.geom_editor.node_edit = false;
            d.geom_editor.last_brush_pt = None;
        }
        GeomEditorStage::MeshingInterfaces => {
            d.geom_editor.step = GeomStep::Meshing;
            d.geom_editor.pick_mode = GeomPickMode::None;
        }
        GeomEditorStage::SketchCad | GeomEditorStage::AssemblyMaterials => {}
    }

    // Ensure synced GeometryAsset exists when entering Interfaces & Regions or Mesh stage for a CadDocument
    if matches!(
        d.geom_editor.stage,
        GeomEditorStage::InterfacesRegions | GeomEditorStage::MeshingInterfaces
    ) {
        ensure_cad_bodies_synced(d, &mut out);
    }

    if d.geom_editor.show_model_preview {
        d.ensure_preview();
        if d.preview_rx.is_some() || (d.preview.is_none() && d.changed_at.is_some()) {
            ui.ctx().request_repaint_after(Duration::from_millis(120));
        }
    }
    sync_model_preview_mode(&mut d.geom_editor, d.preview.as_ref(), d.preview_rev, false);

    // ---- Evaluate / mesh active GeometryAsset (for Mesh stage or legacy Design preview) ----
    let active_case = d.project.cases.cases.iter().position(|c| c.active).unwrap_or(0);
    let env = case_env(&d.project.cases, active_case);
    let active_asset_id = if d.geom_editor.view_target == GeomViewTarget::Asset {
        d.geom_editor.selected_asset
    } else {
        None
    };
    let mut asset_opt = active_asset_id.and_then(|id| d.project.geometry(id).cloned());
    let asset_before = asset_opt.clone();

    let (consumers, needs_mesh, eval_res, mesh_res) = if let Some(ref asset) = asset_opt {
        let asset_id = asset.id;
        let consumers = asset_consumers(&d.project, asset_id);
        let needs_mesh = consumers.iter().any(|(_, kind, _, _)| omp::library::is_kind_family(kind, "fe"));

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
            d.geom_editor.selected_feature = (!asset.features.is_empty()).then_some(asset.features.len() - 1);
        }

        let cur_ctx = (d.geom_rev, d.geom_editor.watch_rev, Some(asset_id), active_case);
        if d.geom_editor.key_ctx != Some(cur_ctx) || d.geom_editor.cached_eval_hash == 0 {
            d.geom_editor.cached_eval_hash =
                eval_cache_key(asset, &d.project.geometries, &env, d.geom_editor.watch_rev);
            d.geom_editor.cached_mesh_key =
                mesh_job_key(asset, &d.project.geometries, &env, d.geom_editor.watch_rev);
            d.geom_editor.key_ctx = Some(cur_ctx);
        }
        let eval_hash = d.geom_editor.cached_eval_hash;
        let mesh_key = d.geom_editor.cached_mesh_key.clone();

        let eval_res = if !asset.features.is_empty() || asset.cad_source.is_some() {
            poll_or_start_eval(ui.ctx(), &mut d.geom_editor, asset, &d.project.geometries, &env, eval_hash)
        } else {
            None
        };

        let want_mesh = d.geom_editor.stage == GeomEditorStage::MeshingInterfaces;
        let mesh_res = if want_mesh && (!asset.features.is_empty() || asset.cad_source.is_some()) {
            poll_or_start_mesh(ui.ctx(), &mut d.geom_editor, asset, &d.project.geometries, &env, &mesh_key)
        } else {
            if !want_mesh {
                d.geom_editor.cancel_mesh_jobs();
            }
            None
        };

        if let Some(Ok(ref mesh)) = mesh_res {
            if !d.geom_editor.brush_radius_custom {
                d.geom_editor.brush_radius = (mesh.mean_edge() * 2.5).max(1e-5);
            }
            let res_hash = resolved_cache_key(asset, &d.geom_editor.last_mesh_key);
            if d.geom_editor.resolved_key != res_hash {
                d.geom_editor.resolved_key = res_hash;
                let prev_ref = eval_res
                    .as_ref()
                    .and_then(|r| r.as_ref().ok())
                    .or(d.geom_editor.last_good_eval.as_ref())
                    .map(|o| &o.preview);
                match resolve_interfaces(mesh, asset, prev_ref) {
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
        (consumers, needs_mesh, eval_res, mesh_res)
    } else {
        d.geom_editor.cancel_jobs();
        (Vec::new(), false, None, None)
    };

    // ---- Right-Docked Inspector Panel (Physics setup, Mesh, or optional legacy feature editor) ----
    let mut actions: Vec<InspectorAction> = Vec::new();
    let show_right_inspector = match d.geom_editor.stage {
        GeomEditorStage::SketchCad => d.geom_editor.cad_feature_inspector_open && asset_opt.is_some(),
        GeomEditorStage::AssemblyMaterials
        | GeomEditorStage::InterfacesRegions
        | GeomEditorStage::MeshingInterfaces => true,
    };

    if show_right_inspector {
        let max_insp_w = (ui.ctx().content_rect().width() * 0.42).clamp(260.0, 440.0);
        let insp_id = if embedded { "omp_geom_inspector_emb" } else { "omp_geom_inspector" };
        let default_w = match d.geom_editor.stage {
            GeomEditorStage::AssemblyMaterials => 350.0,
            _ => 320.0,
        };
        egui::Panel::right(insp_id)
            .default_size(default_w)
            .min_size(250.0)
            .max_size(max_insp_w)
            .resizable(true)
            .frame(
                egui::Frame::new()
                    .fill(theme::panel_fill(dark))
                    .inner_margin(egui::Margin::symmetric(10, 8)),
            )
            .show(ui, |ui| match d.geom_editor.stage {
                GeomEditorStage::SketchCad => {
                    ui.horizontal(|ui| {
                        if let Some(ref asset) = asset_opt {
                            let (tag, col) = theme::dim_badge(asset.dim, dark);
                            ui.label(RichText::new(tag).monospace().strong().color(col));
                            ui.label(RichText::new(&asset.name).strong());
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if icons::tool_button(ui, ic::CLOSE, 13.0, "Close inspector").clicked() {
                                d.geom_editor.cad_feature_inspector_open = false;
                            }
                        });
                    });
                    ui.separator();
                    egui::ScrollArea::vertical()
                        .id_salt("omp_legacy_feat_scroll")
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            if let Some(ref mut asset) = asset_opt {
                                let ex = ExprCtx::new(&d.project.cases);
                                let (dc, rens, acts) = cad_feature_inspector_contents(
                                    ui,
                                    asset,
                                    &d.project.geometries,
                                    &mut d.geom_editor,
                                    &ex,
                                    &eval_res,
                                );
                                out.discrete_commit |= dc;
                                out.renames.extend(rens);
                                actions.extend(acts);
                            }
                        });
                }
                GeomEditorStage::AssemblyMaterials => {
                    viewkit::section_header(ui, "Physics setup", None);
                    if d.geom_editor.view_target != GeomViewTarget::Assembly
                        && cad_workspace::resolve_active_cad_doc_id(&d.geom_editor, &d.project).is_some()
                    {
                        assembly::cad_doc_actions(ui, d, dark);
                    }
                    egui::ScrollArea::vertical()
                        .id_salt(if embedded { "omp_asm_inspector_scroll_emb" } else { "omp_asm_inspector_scroll" })
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            assembly_inspector_contents(ui, d, &mut out);
                        });
                }
                GeomEditorStage::InterfacesRegions => {
                    let badge = asset_opt.as_ref().map(|a| theme::dim_badge(a.dim, dark).0);
                    viewkit::section_header(ui, "Interfaces and regions", badge);
                    egui::ScrollArea::vertical()
                        .id_salt(if embedded {
                            "omp_iface_inspector_scroll_emb"
                        } else {
                            "omp_iface_inspector_scroll"
                        })
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            if let Some(ref mut asset) = asset_opt {
                                let consumer_names: Vec<String> =
                                    consumers.iter().map(|(_, _, n, _)| n.clone()).collect();
                                let (dc, rens) = interfaces_regions_inspector_contents(
                                    ui,
                                    asset,
                                    &mut d.geom_editor,
                                    &consumer_names,
                                    &eval_res,
                                );
                                out.discrete_commit |= dc;
                                out.renames.extend(rens);
                                ui.separator();
                                let (ch_u, dc_u, sel_c) =
                                    used_by_and_bind_ui(ui, &mut d.project, &mut d.geom_editor, asset.id);
                                out.changed |= ch_u;
                                out.discrete_commit |= dc_u;
                                if out.select_comp.is_none() {
                                    out.select_comp = sel_c;
                                }
                            } else {
                                ui.label(
                                    RichText::new(
                                        "No geometry asset selected. Create a CAD document in Design or import a geometry/mesh file.",
                                    )
                                    .small()
                                    .weak(),
                                );
                            }
                        });
                }
                GeomEditorStage::MeshingInterfaces => {
                    let badge = asset_opt.as_ref().map(|a| theme::dim_badge(a.dim, dark).0);
                    viewkit::section_header(ui, "Mesh", badge);
                    egui::ScrollArea::vertical()
                        .id_salt(if embedded { "omp_mesh_inspector_scroll_emb" } else { "omp_mesh_inspector_scroll" })
                        .auto_shrink([false, false])
                        .show(ui, |ui| {
                            if let Some(ref mut asset) = asset_opt {
                                if let Some(deck_path) = deck_path_of(&d.project, asset.id) {
                                    let part = bound_part(&d.project, asset.id);
                                    ui.horizontal_wrapped(|ui| {
                                        let resp = ui
                                            .add_enabled(part.is_some(), egui::Button::new("Apply deck to bound part").small())
                                            .on_hover_text(match part {
                                                Some(_) => "Create supports and loads from the deck and set material",
                                                None => "Bind an FE part to this geometry first",
                                            });
                                        if resp.clicked()
                                            && let Some(p) = part
                                        {
                                            match apply_deck_file(&mut d.project, p, &deck_path) {
                                                Ok(msg) => {
                                                    d.geom_editor.set_status(msg);
                                                    out.changed = true;
                                                    out.discrete_commit = true;
                                                }
                                                Err(e) => d.geom_editor.set_status_as(Severity::Error, format!("Deck not applied: {e}")),
                                            }
                                        }
                                    });
                                    ui.separator();
                                }
                                let expected_shapes = bound_fe_expected_shapes(&d.project, &consumers);
                                let dc = mesh_inspector_contents(
                                    ui,
                                    asset,
                                    &d.project.geometries,
                                    &mut d.geom_editor,
                                    &env,
                                    needs_mesh,
                                    &expected_shapes,
                                    &eval_res,
                                    &mesh_res,
                                );
                                out.discrete_commit |= dc;
                                ui.separator();
                                let (ch_u, dc_u, sel_c) =
                                    used_by_and_bind_ui(ui, &mut d.project, &mut d.geom_editor, asset.id);
                                out.changed |= ch_u;
                                out.discrete_commit |= dc_u;
                                if out.select_comp.is_none() {
                                    out.select_comp = sel_c;
                                }
                            } else {
                                ui.label(
                                    RichText::new(
                                        "No geometry asset selected. Create a CAD document in Design or import a geometry/mesh file.",
                                    )
                                    .small()
                                    .weak(),
                                );
                            }
                        });
                }
            });
    }

    // ---- Central Viewport (Legacy Design preview+CTA, Physics setup 3D, or Mesh/Interfaces 3D) ----
    let mut convert_legacy_id: Option<u32> = None;
    egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| {
        // Legacy GeomOp-only Design stage: banner + "Edit in CAD (convert to SolidCraft)" CTA over OMP 3D preview
        if is_legacy_design && let Some(ref asset) = asset_opt {
            let accent_bg = theme::solid_accent_bg(dark);
            let accent_fg = theme::on_solid(accent_bg);
            egui::Frame::new()
                .fill(theme::panel_alt_fill(dark))
                .stroke(Stroke::new(1.0, theme::border_subtle(dark)))
                .inner_margin(egui::Margin::symmetric(10, 6))
                .show(ui, |ui| {
                    ui.set_min_width(ui.available_width());
                    ui.horizontal_wrapped(|ui| {
                        icons::show(ui, ic::INFO, 14.0, theme::accent(dark));
                        ui.label(
                            RichText::new(format!(
                                "'{}' is made from features. Open it in CAD to sketch and model on it.",
                                asset.name
                            ))
                            .small(),
                        );
                        if ui
                            .add_enabled(
                                asset.dim != GeomDim::D1,
                                egui::Button::new(
                                    RichText::new("Edit in CAD")
                                        .small()
                                        .strong()
                                        .color(accent_fg),
                                )
                                .fill(accent_bg),
                            )
                            .clicked()
                        {
                            convert_legacy_id = Some(asset.id);
                        }
                        if ui
                            .add(
                                egui::Button::new(RichText::new("Features").small())
                                    .selected(d.geom_editor.cad_feature_inspector_open),
                            )
                            .on_hover_text("Show or change the features without opening CAD")
                            .clicked()
                        {
                            d.geom_editor.cad_feature_inspector_open = !d.geom_editor.cad_feature_inspector_open;
                        }
                    });
                });
        }

        // Physics setup stage with native CadDocument
        if d.geom_editor.stage == GeomEditorStage::AssemblyMaterials
            && d.geom_editor.view_target != GeomViewTarget::Assembly
            && let Some(doc_id) = cad_workspace::resolve_active_cad_doc_id(&d.geom_editor, &d.project)
        {
            cad_workspace::show_cad_software_preview(ui, d, &doc_id, dark);
            return;
        }

        // Physics setup stage with legacy AssemblyAsset
        if d.geom_editor.stage == GeomEditorStage::AssemblyMaterials && !d.project.assemblies.is_empty() {
            let (asm_surfaces, asm_j_lines, asm_j_pts, asm_bounds) = assembly_viewport_overlays(d, dark);
            let rect = geom_nav::viewport_rect(ui);
            if (d.geom_editor.fit_requested || !d.geom_editor.view3d.fitted)
                && let Some(b) = asm_bounds
            {
                geom_nav::fit(&mut d.geom_editor.view3d, b);
                d.geom_editor.fit_requested = false;
            }
            d.geom_editor.view3d.ext_nav = true;
            d.geom_editor.nav.left_is_pick = false;
            geom_nav::begin(ui, &mut d.geom_editor.view3d, &mut d.geom_editor.nav, rect, asm_bounds, false);
            let empty_snap = Snapshot::default();
            let opts = DrawOpts {
                lines3d: asm_j_lines,
                surfaces: asm_surfaces,
                points: asm_j_pts,
                bounds: asm_bounds,
                hint: Some(viewkit::nav_hint(viewkit::NavMode::Geometry).into()),
                ..Default::default()
            };
            let _ = d.geom_editor.view3d.show(ui, &[], &empty_snap, &opts);
            let picked = d.geom_editor.cad.selected_inst.and_then(|i| {
                let ai = d.geom_editor.cad.selected_asm;
                let inst = d.project.assemblies.get(ai)?.instances.get(i)?;
                let solid = d.geom_editor.cad.asm_eval_cache.get(&inst.part_id)?;
                Some((inst.transform.clone(), &solid.verts))
            });
            let bounds_of = || {
                let (transform, verts) = picked.as_ref()?;
                let world: Vec<[f64; 3]> = verts.iter().map(|&p| transform_point(transform, p)).collect();
                geom_nav::verts_bounds(&world)
            };
            let bounds_of: &dyn Fn() -> Option<geom_nav::Bounds> = &bounds_of;
            geom_nav::finish(
                ui,
                &mut d.geom_editor.view3d,
                &mut d.geom_editor.nav,
                rect,
                asm_bounds,
                picked.is_some().then_some(bounds_of),
            );
            return;
        }

        // Mesh stage: FE mesh viewport when in Meshing step with a valid mesh
        if d.geom_editor.view_target == GeomViewTarget::Asset
            && d.geom_editor.stage == GeomEditorStage::MeshingInterfaces
            && d.geom_editor.step == GeomStep::Meshing
            && let Some(ref mut asset) = asset_opt
            && let Some(Ok(ref mesh)) = mesh_res
        {
            d.geom_editor.view3d.apply_project_materials(&d.project);
            let mat_tint = asset_material_color(&d.project, asset);
            let dc = viewport_3d_mesh(
                ui,
                asset,
                &mut d.geom_editor,
                mesh,
                mat_tint,
                d.preview.as_ref(),
                d.preview_rev,
            );
            out.discrete_commit |= dc;
            return;
        }

        // Evaluated GeometryAsset 3D viewport (Mesh setup / interface picking, or legacy GeomOp preview)
        if let Some(ref mut asset) = asset_opt {
            d.geom_editor.view3d.apply_project_materials(&d.project);
            let mat_tint = asset_material_color(&d.project, asset);
            let dc = viewport_3d(
                ui,
                asset,
                &mut d.geom_editor,
                &eval_res,
                &mesh_res,
                mat_tint,
                d.preview.as_ref(),
                d.preview_rev,
            );
            out.discrete_commit |= dc;
            return;
        }

        if viewkit::empty_state_cta(
            ui,
            ic::CUBE,
            "No geometry in this model yet",
            "Create a CAD document or import STEP or mesh files in Design.",
            Some("Go to Design"),
        ) {
            d.geom_editor.stage = GeomEditorStage::SketchCad;
        }
    });

    // Write back edited GeometryAsset
    if let (Some(aid), Some(asset), Some(before)) = (active_asset_id, asset_opt, asset_before) {
        if asset != before {
            if let Some(slot) = d.project.geometry_mut(aid) {
                *slot = asset;
            }
            out.changed = true;
        }
        for act in actions {
            match act {
                InspectorAction::PromoteInlineProfile { feat_id, features } => {
                    let name = d.project.unique_geometry_name(&format!(
                        "{} Profile",
                        d.project.geometry(aid).map(|a| a.name.as_str()).unwrap_or("2D")
                    ));
                    let prof_asset = GeometryAsset {
                        name,
                        dim: GeomDim::D2,
                        features,
                        mesh_spec: Some(default_mesh_spec(GeomDim::D2)),
                        ..GeometryAsset::default()
                    };
                    let new_aid = d.project.add_geometry(prof_asset);
                    if let Some(cur) = d.project.geometry_mut(aid)
                        && let Some(feat) = cur.features.iter_mut().find(|f| f.id == feat_id)
                    {
                        match &mut feat.shape {
                            omp::geom::GeomOp::Extrude2D { profile, .. }
                            | omp::geom::GeomOp::Revolve2D { profile, .. } => {
                                **profile = omp::geom::ExtrudeTarget::Profile { asset_id: new_aid, profile: None };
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
                        ImportTarget::ReloadFeature { asset_id: aid, feat_id, path, embed },
                    );
                }
            }
        }
        for ren in out.renames.drain(..) {
            match ren {
                PendingRename::Interface { old, new } => {
                    rename_interface(&mut d.project, aid, &old, &new);
                    out.changed = true;
                    out.discrete_commit = true;
                }
                PendingRename::Region { old, new } => {
                    rename_region(&mut d.project, aid, &old, &new);
                    out.changed = true;
                    out.discrete_commit = true;
                }
                PendingRename::Feature { old, new } => {
                    rename_feature(&mut d.project, aid, &old, &new);
                    out.changed = true;
                    out.discrete_commit = true;
                }
            }
        }
    }

    // Apply lazy legacy-to-CAD conversion if CTA was clicked
    if let Some(aid) = convert_legacy_id.or(d.geom_editor.edit_in_cad.take()) {
        let Doc { project, geom_editor, .. } = d;
        match cad_workspace::convert_legacy_asset_to_cad(geom_editor, project, aid, render_state) {
            Ok(_) => {
                geom_editor.cad_ui.model_edits = 1;
                d.geom_sub = GeomSubView::Cad;
                out.changed = true;
                out.discrete_commit = true;
            }
            Err(e) => geom_editor.cad_ui.set_status(format!("Not opened in CAD: {e}"), Severity::Error),
        }
    }

    // Confirmation modals (Convert to OMP model for CadDocument & legacy AssemblyAsset)
    cad_workspace::show_cad_convert_modal(ui.ctx(), d, &mut out);
    show_assembly_convert_modal(ui.ctx(), d, &mut out);

    out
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
            ImportTarget::NewAsset { path, embed, scale } => {
                let bytes_opt = embed.then_some(bytes.as_slice());
                let is_2d_mesh = detect_mesh_file_dim(&path, bytes_opt) == Some(GeomDim::D2);
                let asset = build_imported_asset_scaled(&path, &d.project, bytes_opt, scale);
                add_and_select_asset(&mut d.project, &mut d.geom_editor, asset);
                if is_2d_mesh {
                    d.geom_editor.set_status_as(
                        Severity::Warn,
                        format!(
                            "Imported '{}' (2D elements detected; loaded under D3 VolumeImport with meshing enabled)",
                            path.display()
                        ),
                    );
                } else {
                    d.geom_editor.set_status(format!("Imported '{}'", path.display()));
                }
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
            d.geom_editor.set_status_as(Severity::Error, e);
            false
        }
        Err(std::sync::mpsc::TryRecvError::Empty) => {
            d.geom_editor.import_job = Some((target, rx));
            ctx.request_repaint_after(Duration::from_millis(50));
            false
        }
        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
            d.geom_editor.set_status_as(Severity::Error, "File import worker stopped unexpectedly");
            false
        }
    }
}
