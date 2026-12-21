//! Unified Geometry Workspace (`Design` | `Physics setup` | `Mesh`):
//! - Compact Geometry stage strip directly underneath the active main ribbon (SolidCraft's CAD
//!   ribbon in `Design`, or OMP's ribbon in `Physics setup` / `Mesh` / fallbacks): segmented stage
//!   tabs (`Design` | `Physics setup` | `Mesh`), active Geometry/CAD document switcher
//!   (`CadDocument`s, legacy `GeometryAsset`s with inline `Convert to CAD`, `+ New CAD document`,
//!   `Import CAD file…`), and contextual face quick actions (`Create interface`, `Assign material`,
//!   `Refine mesh here`).
//! - `Design`: native embedded SolidCraft `SolveApp` (`EmbeddedCadEditor`) when `wgpu` is active,
//!   read-only software `View3D` fallback when `wgpu` is unavailable, or OMP 3D preview with lazy
//!   `Edit in CAD (convert to SolidCraft)` conversion for legacy `GeomOp`-only models.
//! - `Physics setup`: per-occurrence materials, `PhysicsRole`, grounded/fixed flags, joint motors,
//!   native CAD joints, live read-only auto-linked Case parameters, simulation prep, and one-click
//!   Convert to OMP Model.
//! - `Mesh`: conforming FE meshing, quality diagnostics, regions, persistent `GeomSelector::FaceName`
//!   interfaces, and explicit unresolved-face repair (`Re-pick face` / `Snap to nearest face`).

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
use crate::app::ribbon::{GeomSubView, Workspace};
use crate::app::theme;
use crate::app::view3d::DrawOpts;
use crate::app::viewkit;
use crate::app::{View, detach};
use assembly::{assembly_inspector_contents, assembly_viewport_overlays, dispatch_asm_cmd, show_assembly_convert_modal};
use eframe::egui::{
    self, Align, Color32, Layout, Rect, RichText, Sense, Stroke, UiBuilder, Vec2, ViewportCommand, vec2,
};
use eframe::egui_wgpu::RenderState;
use inspector::{cad_feature_inspector_contents, mesh_interfaces_inspector_contents};
use left_rail::{show_delete_modal, trigger_import_dialog};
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

/// Renders the Geometry workspace directly inside the main window's `Workspace::Geometry` central stage.
pub fn show_embedded(ui: &mut egui::Ui, d: &mut Doc, render_state: Option<&RenderState>) {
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

    let mut out = editor_contents_impl(ui, d, render_state, true);
    out.changed |= cmd_out.changed;
    out.discrete_commit |= cmd_out.discrete_commit;
    if out.select_comp.is_none() {
        out.select_comp = cmd_out.select_comp;
    }

    // Two-way sync back to `d.geom_sub`.
    d.geom_sub = match d.geom_editor.stage {
        GeomEditorStage::SketchCad => GeomSubView::Cad,
        GeomEditorStage::AssemblyMaterials => GeomSubView::Assembly,
        GeomEditorStage::MeshingInterfaces => GeomSubView::Mesh,
    };
    d.geom_editor.last_geom_sub = Some(d.geom_sub);

    let ptr_down = ui.input(|i| i.pointer.any_down());
    let typing =
        ui.ctx().egui_wants_keyboard_input() && (out.changed || d.edit_at.elapsed() < Duration::from_millis(900));
    d.geom_editor.interacting = ptr_down || typing;

    if out.changed {
        sync_geometries(&mut d.project);
        prune_dangling_geom_connections(&mut d.project);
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
        "file.import" | "asm.insert" => {
            match d.geom_editor.stage {
                GeomEditorStage::MeshingInterfaces => {
                    let (ch, dc) = trigger_import_dialog(ctx, &mut d.project, &mut d.geom_editor);
                    out.changed |= ch;
                    out.discrete_commit |= dc;
                }
                GeomEditorStage::SketchCad | GeomEditorStage::AssemblyMaterials => {
                    let Doc { project, geom_editor, .. } = d;
                    match cad_workspace::import_into_cad(geom_editor, project, render_state) {
                        Ok(true) => {
                            out.changed = true;
                            out.discrete_commit = true;
                        }
                        Ok(false) => {}
                        Err(e) => geom_editor.cad_ui.set_status(format!("Import failed: {e}"), true),
                    }
                }
            }
            return;
        }
        _ => {}
    }

    if cmd.starts_with("asm.") || cmd.starts_with("prep.") {
        d.geom_editor.stage = GeomEditorStage::AssemblyMaterials;
        dispatch_asm_cmd(cmd, d, out);
        return;
    }
    if cmd.starts_with("mesh.") {
        d.geom_editor.stage = GeomEditorStage::MeshingInterfaces;
        dispatch_mesh_cmd(ctx, cmd, d, out);
        return;
    }
    if cmd == "inspect.section" || cmd == "inspect.measure" {
        match d.geom_editor.stage {
            GeomEditorStage::AssemblyMaterials => dispatch_asm_cmd(cmd, d, out),
            GeomEditorStage::MeshingInterfaces => dispatch_mesh_cmd(ctx, cmd, d, out),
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
                && asset.mesh_spec.is_none()
            {
                asset.mesh_spec = Some(default_mesh_spec(asset.dim));
                out.changed = true;
                out.discrete_commit = true;
            }
            d.geom_editor.last_mesh_key.clear();
            d.geom_editor.mesh_failed = None;
            d.geom_editor.mesh_now = true;
            d.geom_editor.mesh_asked = true;
            d.geom_editor.set_status("Generating mesh…");
        }
        "mesh.size" => {
            d.geom_editor.step = GeomStep::Meshing;
            d.geom_editor.pick_mode = GeomPickMode::None;
            if let Some(aid) = d.geom_editor.selected_asset
                && let Some(asset) = d.project.geometry_mut(aid)
                && asset.mesh_spec.is_none()
            {
                asset.mesh_spec = Some(default_mesh_spec(asset.dim));
                out.changed = true;
                out.discrete_commit = true;
            }
            d.geom_editor.set_status("Set the element size in the panel on the right");
        }
        "mesh.refine" => {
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
            d.geom_editor.set_status("The mesh is finer at curved surfaces and in narrow gaps. Adjust it under Advanced meshing.");
        }
        "mesh.quality" | "mesh.check" => {
            d.geom_editor.step = GeomStep::Meshing;
            d.geom_editor.pick_mode = GeomPickMode::None;
            if cmd == "mesh.check" {
                d.geom_editor.show_bad_elements = !d.geom_editor.show_bad_elements;
            }
            let msg = d.geom_editor.last_report.as_ref().map(|rep| {
                format!(
                    "Mesh quality: {} nodes, {} elements ({} inverted, {} skewed)",
                    rep.n_nodes, rep.n_elems, rep.n_inverted, rep.n_skewed
                )
            });
            if let Some(msg) = msg {
                d.geom_editor.set_status(msg);
            } else {
                d.geom_editor.mesh_now = true;
                d.geom_editor.mesh_asked = true;
            d.geom_editor.set_status("Generating mesh…");
            }
        }
        "mesh.add_interface" => {
            d.geom_editor.step = GeomStep::Setup;
            d.geom_editor.node_edit = false;
            if let Some(aid) = d.geom_editor.selected_asset
                && let Some(asset) = d.project.geometry_mut(aid)
            {
                let mut n = asset.interfaces.len() + 1;
                while asset.interfaces.iter().any(|i| i.name == format!("iface_{n}")) {
                    n += 1;
                }
                let name = format!("iface_{n}");
                let (entity_kind, pick) = match asset.dim {
                    GeomDim::D1 => (GeomEntityKind::Point, GeomPickMode::PickPoint),
                    GeomDim::D2 => (GeomEntityKind::Line, GeomPickMode::PickEdge),
                    GeomDim::D3 => (GeomEntityKind::Face, GeomPickMode::PickFace),
                };
                asset.interfaces.push(GeomInterfaceDef {
                    name: name.clone(),
                    entity_kind,
                    selectors: Vec::new(),
                    surface_only: true,
                    frame_axis: None,
                    default_domain: None,
                });
                d.geom_editor.selected_iface = Some(name.clone());
                d.geom_editor.pick_mode = pick;
                d.geom_editor.set_status(format!("Added interface '{name}' — click in the viewport to pick geometry"));
                out.changed = true;
                out.discrete_commit = true;
            } else {
                d.geom_editor.set_status("Create or select a geometry asset first");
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
                d.geom_editor.set_status(format!("Click a {lbl} in the viewport to add to the selected interface"));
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
                d.geom_editor.set_status("Create or select a geometry asset first");
            }
        }
        "inspect.measure" => {
            let msg = d.geom_editor.last_good_eval.as_ref().map(|eval| {
                let p = &eval.preview.props;
                format!(
                    "Volume = {} m³, Area = {} m²",
                    omp::model::fmt_num(p.volume),
                    omp::model::fmt_num(p.area)
                )
            });
            d.geom_editor.set_status(msg.unwrap_or_else(|| "No evaluated geometry available to measure".into()));
        }
        "inspect.section" => {
            d.geom_editor.show_edges = !d.geom_editor.show_edges;
            d.geom_editor.set_status(if d.geom_editor.show_edges {
                "Boundary edge overlay enabled"
            } else {
                "Boundary edge overlay hidden"
            });
        }
        "file.import" => {
            let (ch, dc) = trigger_import_dialog(ctx, &mut d.project, &mut d.geom_editor);
            out.changed |= ch;
            out.discrete_commit |= dc;
        }
        _ => {}
    }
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
        // In Design stage with embedded CAD active, SolidCraft handles Cmd/Ctrl+Z and Cmd/Ctrl+Y natively.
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

        let out = editor_contents_impl(ui, d, render_state, false);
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
    select_asm: Option<usize>,
    new_doc: bool,
    import_step: bool,
    import_file: bool,
    refine_face: Option<(String, String)>,
    assign_material: Option<(String, String, bool)>,
    create_interface: Option<(String, String)>,
    toggle_model_preview: bool,
}

/// Compact ~30 px Geometry stage strip directly underneath the active main ribbon:
/// - Left: segmented stage tabs (`Design` | `Physics setup` | `Mesh`)
/// - Center: active Geometry/CAD document dropdown switcher (`CadDocument`s, legacy `GeometryAsset`s
///   with inline `Convert to CAD`, `+ New CAD document`, `Import CAD file…`)
/// - Right (contextual): when a face is selected, quick actions (`Create interface`, `Assign material`,
///   `Refine mesh here`).
fn draw_geometry_stage_strip_ui(ui: &mut egui::Ui, d: &mut Doc, show_ws_dropdown: bool) -> StageStripActions {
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

                if show_ws_dropdown {
                    // ---- Left: Workspace dropdown (Design | Physics setup | Mesh) ----
                    let cur_label = match d.geom_editor.stage {
                        GeomEditorStage::SketchCad => "Design",
                        GeomEditorStage::AssemblyMaterials => "Physics setup",
                        GeomEditorStage::MeshingInterfaces => "Mesh",
                    };
                    ui.menu_button(
                        (
                            icons::atom_sized(ic::SLIDERS, 13.0),
                            RichText::new(format!("{cur_label} ▾")).small().strong(),
                        ),
                        |ui| {
                            ui.set_min_width(240.0);
                            ui.label(RichText::new("Workspace").small().strong().color(theme::ink_muted(dark)));
                            ui.separator();
                            for (stage, label, sub, desc) in [
                                (
                                    GeomEditorStage::SketchCad,
                                    "Design",
                                    GeomSubView::Cad,
                                    "Parametric 3D CAD and sketching",
                                ),
                                (
                                    GeomEditorStage::AssemblyMaterials,
                                    "Physics setup",
                                    GeomSubView::Assembly,
                                    "Materials, physics roles, joints, and model conversion",
                                ),
                                (
                                    GeomEditorStage::MeshingInterfaces,
                                    "Mesh",
                                    GeomSubView::Mesh,
                                    "Finite-element mesh generation and persistent interfaces",
                                ),
                            ] {
                                let sel = d.geom_editor.stage == stage;
                                let resp = ui.selectable_label(sel, RichText::new(label).strong()).on_hover_text(desc);
                                if resp.clicked() {
                                    if !sel {
                                        actions.switch_stage = Some((stage, sub));
                                    }
                                    ui.close();
                                }
                            }
                        },
                    );

                    ui.separator();
                }

                // ---- Center: Active Geometry / CAD document dropdown switcher ----
                draw_doc_switcher(ui, d, dark, &mut actions);

                // ---- What the last action did, for a few seconds ----
                let cad_ui = &d.geom_editor.cad_ui;
                let shown_for = std::time::Duration::from_secs(if cad_ui.status_is_err { 30 } else { 8 });
                if let Some(left) = cad_ui.status_at.and_then(|t| shown_for.checked_sub(t.elapsed())) {
                    let (icon, col) = if cad_ui.status_is_err {
                        (ic::WARNING, theme::warn(dark))
                    } else {
                        (ic::CHECK, theme::ink_secondary(dark))
                    };
                    icons::show(ui, icon, 13.0, col);
                    let width = (ui.available_width() - 360.0).max(120.0);
                    ui.allocate_ui_with_layout(vec2(width, 20.0), Layout::left_to_right(Align::Center), |ui| {
                        ui.add(egui::Label::new(RichText::new(&cad_ui.status_msg).small().color(col)).truncate())
                            .on_hover_text(&cad_ui.status_msg);
                    });
                    ui.ctx().request_repaint_after(left);
                }

                // ---- Right: Contextual face quick actions ----
                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    if let Some((body_name, face_name)) = d.geom_editor.last_selection.faces.first().cloned() {
                        draw_face_quick_actions(ui, d, &body_name, &face_name, dark, &mut actions);
                    } else if d.geom_editor.stage != GeomEditorStage::SketchCad {
                        let preview_on = d.geom_editor.show_model_preview;
                        if ui
                            .add(
                                egui::Button::selectable(preview_on, RichText::new("Model preview").small())
                                    .frame_when_inactive(false),
                            )
                            .on_hover_text("Overlay the full 3D model preview alongside the active geometry")
                            .clicked()
                        {
                            actions.toggle_model_preview = true;
                        }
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
        d.geom_editor.selected_asset = Some(aid);
        d.geom_editor.view_target = GeomViewTarget::Asset;
        d.geom_editor.reset_for_asset_switch();
        d.geom_editor.fit_requested = true;
        if let Some(doc_id) = cad_doc {
            let Doc { project, geom_editor, .. } = d;
            cad_workspace::switch_cad_document(geom_editor, project, &doc_id, render_state);
        } else {
            // Explicitly viewing a legacy GeometryAsset without converting yet.
            d.geom_editor.embedded_doc_id = None;
        }
    }
    if let Some(aid) = actions.convert_asset {
        let Doc { project, geom_editor, .. } = d;
        match cad_workspace::convert_legacy_asset_to_cad(geom_editor, project, aid, render_state) {
            Ok(_) => {
                out.changed = true;
                strip_dc = true;
            }
            Err(e) => geom_editor.cad_ui.set_status(format!("Not opened in CAD: {e}"), true),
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
    if actions.import_step {
        let Doc { project, geom_editor, .. } = d;
        match cad_workspace::import_into_cad(geom_editor, project, render_state) {
            Ok(true) => {
                out.changed = true;
                strip_dc = true;
            }
            Ok(false) => {}
            Err(e) => geom_editor.cad_ui.set_status(format!("Import failed: {e}"), true),
        }
    }
    if actions.import_file {
        let (ch, dc) = trigger_import_dialog(ctx, &mut d.project, &mut d.geom_editor);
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
        if d.geom_editor.stage == GeomEditorStage::SketchCad {
            d.geom_editor.cad_ui.model_edits += 1;
            d.geom_editor.cad_ui.model_undone = 0;
        }
    }
}

fn draw_geometry_stage_strip(
    ui: &mut egui::Ui,
    d: &mut Doc,
    render_state: Option<&RenderState>,
    out: &mut EditorOut,
) {
    let actions = draw_geometry_stage_strip_ui(ui, d, true);
    apply_stage_strip_actions(ui.ctx(), d, render_state, actions, out);
}

fn draw_doc_switcher(
    ui: &mut egui::Ui,
    d: &Doc,
    dark: bool,
    actions: &mut StageStripActions,
) {
    let active_cad_id = cad_workspace::resolve_active_cad_doc_id(&d.geom_editor, &d.project);
    let current_label = if d.geom_editor.view_target == GeomViewTarget::Assembly
        && let Some(a) = d.project.assemblies.get(d.geom_editor.cad.selected_asm)
    {
        format!("Assembly: {}", a.name)
    } else if d.geom_editor.stage == GeomEditorStage::MeshingInterfaces
        && let Some(aid) = d.geom_editor.selected_asset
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
    };

    let mut action_switch_doc: Option<String> = None;
    let mut action_select_asset: Option<u32> = None;
    let mut action_convert_asset: Option<u32> = None;
    let mut action_select_asm: Option<usize> = None;
    let mut action_new_doc = false;
    let mut action_import_step = false;
    let mut action_import_file = false;

    ui.menu_button(
        (icons::atom_sized(ic::CUBE, 13.0), RichText::new(format!("{current_label} ▾")).small().strong()),
        |ui| {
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
                    if ui.selectable_label(sel, name).clicked() {
                        action_switch_doc = Some(id.clone());
                        ui.close();
                    }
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
                            action_select_asset = Some(*aid);
                            ui.close();
                        }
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
                            action_select_asset = Some(*aid);
                            ui.close();
                        }
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui
                                .add_enabled(*dim != GeomDim::D1, egui::Button::new("Edit in CAD").small())
                                .on_hover_text("Turn the features of this geometry into a CAD design. The model keeps using the same geometry.")
                                .clicked()
                            {
                                action_convert_asset = Some(*aid);
                                ui.close();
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
                        action_select_asm = Some(i);
                        ui.close();
                    }
                }
            }

            ui.separator();
            if ui.add(icons::button(ic::PLUS, "New CAD document")).clicked() {
                action_new_doc = true;
                ui.close();
            }
            if ui.add(icons::button(ic::IMPORT, "Import CAD file…")).clicked() {
                action_import_step = true;
                ui.close();
            }
            if ui
                .add(icons::button(ic::IMPORT, "Import as geometry…"))
                .on_hover_text("A geometry without a CAD design: BREP, STL, OBJ, Gmsh .msh, Abaqus .inp, Nastran .bdf or CSV points")
                .clicked()
            {
                action_import_file = true;
                ui.close();
            }
        },
    );

    actions.switch_doc = action_switch_doc;
    actions.select_asset = action_select_asset;
    actions.convert_asset = action_convert_asset;
    actions.select_asm = action_select_asm;
    actions.new_doc = action_new_doc;
    actions.import_step = action_import_step;
    actions.import_file = action_import_file;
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
) -> EditorOut {
    let dark = ui.visuals().dark_mode;
    if d.geom_editor.last_synced_dark != Some(dark) {
        theme::sync_solidcraft(dark);
        d.geom_editor.last_synced_dark = Some(dark);
    }

    let mut out = EditorOut { changed: false, discrete_commit: false, select_comp: None, renames: Vec::new() };

    // Every message of the workspace is shown in one place, the stage strip.
    for msg in [std::mem::take(&mut d.geom_editor.status), std::mem::take(&mut d.geom_editor.cad.asm_status)] {
        if !msg.is_empty() {
            let failed = msg.to_lowercase().contains("failed");
            d.geom_editor.cad_ui.set_status(msg, failed);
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

    // Poll async file import job
    if poll_import_job(ui.ctx(), d) {
        if d.geom_editor.watch.enabled {
            sync_stamps(&d.project, &mut d.geom_editor.watch);
        }
        out.changed = true;
        out.discrete_commit = true;
    }

    // Confirm delete modal
    if show_delete_modal(ui.ctx(), &mut d.project, &mut d.geom_editor) {
        out.changed = true;
        out.discrete_commit = true;
    }

    // Detached titlebar (only when popped out)
    if !embedded {
        draw_detached_titlebar(ui, d);
    }

    // Track discrete project edits from file-watch / import / delete above before Design runs.
    if out.discrete_commit && d.geom_editor.stage == GeomEditorStage::SketchCad {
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
        // Place the Geometry stage/part strip underneath SolidCraft's CAD ribbon when live CAD is
        // active, or directly underneath OMP's main ribbon / detached titlebar in fallback views.
        let mut strip_actions = StageStripActions::default();
        let show_strip_ws_dropdown = !cad_workspace::uses_embedded_cad_ribbon(d, render_state.is_some());
        let (rendered, requested_stage) = cad_workspace::show_design_viewport(
            ui,
            d,
            render_state,
            GEOM_STAGE_STRIP_H,
            |ui, d| {
                strip_actions = draw_geometry_stage_strip_ui(ui, d, show_strip_ws_dropdown);
            },
            &mut out,
        );
        if let Some(req) = requested_stage {
            strip_actions.switch_stage = Some(req);
        }
        if !rendered {
            egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| {
                // Fallback when project has only legacy assemblies and no CadDocument / GeometryAssets
                let has_asms = !d.project.assemblies.is_empty();
                if has_asms {
                    viewkit::empty_state(
                        ui,
                        ic::CUBE,
                        "Imported assembly model",
                        "Switch to Physics setup to configure materials and joints, or create a new CAD document above.",
                    );
                } else {
                    viewkit::empty_state(
                        ui,
                        ic::CUBE,
                        "No CAD document yet",
                        "Choose 'New CAD document' or 'Import CAD file…' in the menu above.",
                    );
                }
            });
        }
        apply_stage_strip_actions(ui.ctx(), d, render_state, strip_actions, &mut out);
        cad_workspace::show_cad_convert_modal(ui.ctx(), d, &mut out);
        show_assembly_convert_modal(ui.ctx(), d, &mut out);
        return out;
    }

    // Compact Geometry stage strip (~30 px) directly underneath OMP's main ribbon (or detached
    // titlebar) for Physics setup, Mesh, and legacy feature-based Design preview.
    draw_geometry_stage_strip(ui, d, render_state, &mut out);

    // Ensure synced GeometryAsset exists when entering Mesh stage for a CadDocument
    if d.geom_editor.stage == GeomEditorStage::MeshingInterfaces
        && d.geom_editor.selected_asset.is_none()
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

        let want_mesh = d.geom_editor.stage == GeomEditorStage::MeshingInterfaces
            && (d.geom_editor.step == GeomStep::Meshing || d.geom_editor.node_edit);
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
        GeomEditorStage::AssemblyMaterials | GeomEditorStage::MeshingInterfaces => true,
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
                GeomEditorStage::MeshingInterfaces => {
                    let badge = asset_opt.as_ref().map(|a| theme::dim_badge(a.dim, dark).0);
                    viewkit::section_header(ui, "Mesh and interfaces", badge);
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
                                                Err(e) => d.geom_editor.set_status(format!("Deck not applied: {e}")),
                                            }
                                        }
                                    });
                                    ui.separator();
                                }
                                let consumer_names: Vec<String> =
                                    consumers.iter().map(|(_, _, n, _)| n.clone()).collect();
                                let (dc, rens) = mesh_interfaces_inspector_contents(
                                    ui,
                                    asset,
                                    &d.project.geometries,
                                    &mut d.geom_editor,
                                    &env,
                                    needs_mesh,
                                    &consumer_names,
                                    &eval_res,
                                    &mesh_res,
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
            geom_nav::begin(ui, &mut d.geom_editor.view3d, &mut d.geom_editor.nav, rect, asm_bounds, false);
            let empty_snap = Snapshot::default();
            let opts = DrawOpts {
                lines3d: asm_j_lines,
                surfaces: asm_surfaces,
                points: asm_j_pts,
                bounds: asm_bounds,
                hint: Some("drag: orbit · shift+drag: pan · wheel: zoom · double-click middle: fit".into()),
                ..Default::default()
            };
            let _ = d.geom_editor.view3d.show(ui, &[], &empty_snap, &opts);
            geom_nav::finish(ui, &mut d.geom_editor.view3d, &mut d.geom_editor.nav, rect, asm_bounds, asm_bounds);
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

        viewkit::empty_state(
            ui,
            ic::CUBE,
            "No geometry in this model yet",
            "Switch to Design to create a CAD document or import STEP / mesh files.",
        );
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
            Err(e) => geom_editor.cad_ui.set_status(format!("Not opened in CAD: {e}"), true),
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
