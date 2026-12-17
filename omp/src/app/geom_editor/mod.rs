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

mod assembly;
mod inspector;
mod left_rail;
mod op_editors;
mod state;
mod viewport;

pub(crate) use left_rail::used_by_and_bind_ui;
pub(crate) use state::{
    EditorOut, GeomViewTarget, PendingDeleteModal, asset_consumers, default_mesh_spec, eval_assembly_solids,
    feature_templates, geom_op_name,
};
pub use state::{GEOMETRY_IMPORT_EXTS, GeomEditorStage, GeomEditorState, GeomPickMode, GeomStep, import_geometry_file};
#[allow(unused_imports)]
pub(crate) use viewport::{append_model_preview_cfd, sync_model_preview_ghost, sync_model_preview_mode, union_bounds};

use crate::app::canvas::Selection;
use crate::app::doc::Doc;
use crate::app::geom_nav;
use crate::app::icons::{self, Icon, ui as ic};
use crate::app::props::ExprCtx;
use crate::app::ribbon::{GeomSubView, Workspace};
use crate::app::solidcraft_ui;
use crate::app::theme;
use crate::app::view3d::{CadPreview, DrawOpts, PickEntityKind};
use crate::app::viewkit;
use crate::app::{View, detach};
use assembly::{assembly_inspector_contents, assembly_viewport_overlays, dispatch_asm_cmd, show_assembly_convert_modal};
use eframe::egui::{
    self, Align, Color32, Layout, Rect, RichText, Sense, Stroke, UiBuilder, Vec2, ViewportCommand, pos2, vec2,
};
use inspector::{cad_feature_inspector_contents, mesh_interfaces_inspector_contents};
use left_rail::{show_delete_modal, trigger_import_dialog};
use omp::geom::convert;
use omp::geom::eval::case_env;
use omp::geom::mesh::resolve_interfaces;
use omp::geom::sync::{
    prune_dangling_geom_connections, rename_feature, rename_interface, rename_region, sync_geometries,
};
use omp::geom::watch::{count_watched_files, poll_watched_geometries, sync_stamps};
use omp::geom::{
    BoolOpOrMod, ExtrudeTarget, GeomDim, GeomEntityKind, GeomFeature, GeomInterfaceDef, GeomOp, GeometryAsset,
    MeshPreset, ParamNum, RegionTag, v2_num, v3_num,
};
use omp::model::Project;
use omp::run::Snapshot;
use serde_json::json;
use solidcraft_embed::M_TO_MM;
use state::*;
use std::sync::mpsc::channel;
use std::time::Duration;
use viewport::{viewport_2d, viewport_3d, viewport_3d_mesh};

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

/// Renders the Geometry Editor directly inside the main window's `Workspace::Geometry` central stage.
///
/// Reuses the same inner body as [`geom_editor_window`], hiding the duplicate internal top stage bar
/// and SolidCraft ribbon (the app's unified Geometry workflow ribbon controls stage switching,
/// contextual sketch mode, and CAD/assembly/mesh commands via `omp_cad_cmd`) while keeping a compact
/// bottom feature history strip in the CAD stage.
pub fn show_embedded(ui: &mut egui::Ui, d: &mut Doc) {
    let dark = ui.visuals().dark_mode;
    if d.geom_editor.last_synced_dark != Some(dark) {
        theme::sync_solidcraft(dark);
        d.geom_editor.last_synced_dark = Some(dark);
    }

    d.geom_editor.reconcile_selection(&d.project);

    let prev_sub = d.geom_editor.last_geom_sub;
    d.geom_editor.stage = match d.geom_sub {
        GeomSubView::Cad | GeomSubView::Sketch => GeomEditorStage::SketchCad,
        GeomSubView::Assembly => GeomEditorStage::AssemblyMaterials,
        GeomSubView::Mesh => GeomEditorStage::MeshingInterfaces,
    };

    // Consume pending command queued by the app's unified Geometry workflow ribbon.
    let cad_cmd: Option<String> = ui.ctx().data_mut(|m| {
        let id = egui::Id::unique("omp_cad_cmd");
        let v = m.get_temp::<String>(id);
        if v.is_some() {
            m.remove::<String>(id);
        }
        v
    });

    let mut cmd_out = EditorOut { changed: false, discrete_commit: false, select_comp: None, renames: Vec::new() };

    // Sync contextual Sketch mode entry/exit initiated from the app ribbon (`New sketch` / `Finish sketch` / `Cancel`).
    let is_2d_asset = d.geom_editor.view_target == GeomViewTarget::Asset
        && d.geom_editor
            .selected_asset
            .and_then(|id| d.project.geometry(id))
            .is_some_and(|g| g.dim == GeomDim::D2);
    if d.geom_sub == GeomSubView::Sketch && prev_sub != Some(GeomSubView::Sketch) {
        if is_2d_asset {
            // 2D GeometryAsset already edits directly on the 2D sketch canvas
            d.geom_editor.cad_feature_inspector_open = true;
            d.geom_sub = GeomSubView::Cad;
        } else if cad_cmd.as_deref().is_none_or(|c| !c.starts_with("sketch.")) {
            d.geom_editor.view_target = GeomViewTarget::Asset;
            solidcraft_ui::ensure_sketch_mode(d, true, &mut cmd_out);
        }
    } else if prev_sub == Some(GeomSubView::Sketch) && d.geom_sub != GeomSubView::Sketch {
        solidcraft_ui::ensure_sketch_mode(d, false, &mut cmd_out);
    }

    if let Some(cmd) = cad_cmd {
        dispatch_embedded_cmd(ui.ctx(), &cmd, d, &mut cmd_out);
    }

    if (d.geom_editor.pick_mode != GeomPickMode::None || d.geom_editor.node_edit)
        && !ui.ctx().egui_wants_keyboard_input()
        && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Escape))
    {
        d.geom_editor.pick_mode = GeomPickMode::None;
        d.geom_editor.node_edit = false;
        d.geom_editor.last_brush_pt = None;
    }

    let mut out = editor_contents_impl(ui, d, true);
    out.changed |= cmd_out.changed;
    out.discrete_commit |= cmd_out.discrete_commit;
    if out.select_comp.is_none() {
        out.select_comp = cmd_out.select_comp;
    }

    if solidcraft_ui::persist_cad_part(d, false) {
        out.changed = true;
        out.discrete_commit = true;
    }
    if d.geom_editor.solidcraft.has_pending_persist() {
        ui.ctx().request_repaint_after(Duration::from_millis(120));
    }

    // Two-way sync back to `d.geom_sub` (e.g. keyboard `S` / `Esc` sketch transitions or stage jumps).
    d.geom_sub = match d.geom_editor.stage {
        GeomEditorStage::SketchCad => {
            if d.geom_editor.solidcraft.host.active_sketch().is_some() {
                GeomSubView::Sketch
            } else {
                GeomSubView::Cad
            }
        }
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
}

/// Adds a matching OMP `GeomFeature` directly onto an existing OMP parametric 3D `GeometryAsset`
/// (one without a SolidCraft B-rep document) when a primitive/modify button is clicked in CAD.
fn try_add_omp_parametric_cmd(cmd: &str, d: &mut Doc, out: &mut EditorOut) -> bool {
    if d.geom_editor.view_target != GeomViewTarget::Asset {
        return false;
    }
    let Some(aid) = d.geom_editor.selected_asset else {
        return false;
    };
    let Some((dim, name, has_feats)) = d.project.geometry(aid).map(|g| (g.dim, g.name.clone(), !g.features.is_empty()))
    else {
        return false;
    };
    if dim == GeomDim::D2 {
        let shape_opt = match cmd {
            "sketch.rect" | "sketch.rectangle.two_point" => Some((
                "Rect",
                GeomOp::Rect { center: v2_num([0.0, 0.0]), size: v2_num([0.2, 0.1]), angle_deg: ParamNum::Num(0.0) },
                BoolOpOrMod::Union,
            )),
            "sketch.circle" | "sketch.circle.center" => {
                Some(("Circle", GeomOp::Circle { center: v2_num([0.0, 0.0]), radius: ParamNum::Num(0.08) }, BoolOpOrMod::Union))
            }
            "sketch.line" => Some((
                "Profile",
                GeomOp::Sketch {
                    start: v2_num([-0.1, 0.0]),
                    segs: vec![omp::geom2d::Seg::Line { to: [0.1, 0.0] }],
                    closed: false,
                },
                BoolOpOrMod::Union,
            )),
            _ => None,
        };
        if let Some((lbl, shape, op)) = shape_opt
            && let Some(g) = d.project.geometry_mut(aid)
        {
            let nid = g.alloc_feature_id();
            g.features.push(GeomFeature { id: nid, name: format!("{lbl}{nid}"), enabled: true, op, region: None, shape });
            d.geom_editor.selected_feature = Some(g.features.len() - 1);
            d.geom_editor.cad_feature_inspector_open = true;
            d.geom_editor.stage = GeomEditorStage::SketchCad;
            d.geom_editor.set_status(format!("Added {lbl} to 2D sketch '{name}'"));
            out.changed = true;
            out.discrete_commit = true;
            return true;
        }
        return false;
    }
    if dim != GeomDim::D3 || !has_feats || solidcraft_ui::asset_has_solidcraft(&d.geom_editor.solidcraft, &d.project, &name)
    {
        return false;
    }
    let feat_opt = match cmd {
        "solid.box" => Some((
            "Box",
            GeomOp::Box { center: v3_num([0.0; 3]), size: v3_num([0.1, 0.06, 0.04]), rot_deg: v3_num([0.0; 3]) },
            BoolOpOrMod::Union,
        )),
        "solid.cylinder" => Some((
            "Cylinder",
            GeomOp::Cylinder { a: v3_num([0.0, 0.0, -0.03]), b: v3_num([0.0, 0.0, 0.03]), radius: ParamNum::Num(0.02) },
            BoolOpOrMod::Union,
        )),
        "solid.hole" => Some((
            "Hole",
            GeomOp::Cylinder { a: v3_num([0.0, 0.0, -0.05]), b: v3_num([0.0, 0.0, 0.05]), radius: ParamNum::Num(0.008) },
            BoolOpOrMod::Subtract,
        )),
        "solid.sphere" => {
            Some(("Sphere", GeomOp::Sphere { center: v3_num([0.0; 3]), radius: ParamNum::Num(0.03) }, BoolOpOrMod::Union))
        }
        "solid.extrude" => feature_templates(GeomDim::D3).into_iter().find(|(l, _, _)| *l == "Extrude 2D"),
        "solid.revolve" => feature_templates(GeomDim::D3).into_iter().find(|(l, _, _)| *l == "Revolve 2D"),
        "solid.fillet" => Some(("Fillet", GeomOp::Fillet { edge_ids: Vec::new(), radius: ParamNum::Num(0.003) }, BoolOpOrMod::Modify)),
        "solid.chamfer" => {
            Some(("Chamfer", GeomOp::Chamfer { edge_ids: Vec::new(), dist: ParamNum::Num(0.003) }, BoolOpOrMod::Modify))
        }
        _ => None,
    };
    if let Some((lbl, shape, op)) = feat_opt
        && let Some(g) = d.project.geometry_mut(aid)
    {
        let nid = g.alloc_feature_id();
        g.features.push(GeomFeature { id: nid, name: format!("{lbl}{nid}"), enabled: true, op, region: None, shape });
        d.geom_editor.selected_feature = Some(g.features.len() - 1);
        d.geom_editor.cad_feature_inspector_open = true;
        d.geom_editor.solidcraft.ribbon.active_tool = None;
        d.geom_editor.solidcraft.edit_feature = None;
        d.geom_editor.stage = GeomEditorStage::SketchCad;
        d.geom_editor.eval_immediate = true;
        d.geom_editor.set_status(format!("Added {lbl} feature to '{name}'"));
        out.changed = true;
        out.discrete_commit = true;
        return true;
    }
    false
}

fn dispatch_embedded_cmd(ctx: &egui::Context, cmd: &str, d: &mut Doc, out: &mut EditorOut) {
    match cmd {
        "geom.new_3d" => {
            let (_id, name) = {
                let Doc { project, geom_editor, .. } = d;
                solidcraft_ui::create_new_3d_cad_part(
                    &mut geom_editor.solidcraft,
                    project,
                    &mut geom_editor.selected_asset,
                    out,
                )
            };
            d.geom_editor.view_target = GeomViewTarget::Asset;
            d.geom_editor.stage = GeomEditorStage::SketchCad;
            d.geom_editor.reset_for_asset_switch();
            d.geom_editor.cad_feature_inspector_open = false;
            d.geom_editor.view3d.fitted = false;
            d.geom_editor
                .solidcraft
                .set_status(format!("Created 3D CAD part '{name}' — start a sketch (S) or add a primitive"), false);
            return;
        }
        "geom.new_2d" => {
            let mut a = convert::rect2d("Sketch2D", [0.0, 0.0], [0.2, 0.1], 0.0);
            if let Some(sp) = a.mesh_spec.as_mut() {
                sp.preset = Some(MeshPreset::Medium);
            }
            add_and_select_asset(&mut d.project, &mut d.geom_editor, a);
            if let Some(aid) = d.geom_editor.selected_asset
                && let Some(gname) = d.project.geometry(aid).map(|g| g.name.clone())
            {
                let Doc { project, geom_editor, .. } = d;
                solidcraft_ui::switch_to_asset_part(&mut geom_editor.solidcraft, project, &gname, Some(aid), out);
                geom_editor.set_status(format!("Created 2D sketch '{gname}' — drag handles or edit in inspector"));
            }
            d.geom_editor.stage = GeomEditorStage::SketchCad;
            d.geom_editor.selected_feature = Some(0);
            d.geom_editor.cad_feature_inspector_open = true;
            d.geom_editor.solidcraft.ribbon.active_tool = None;
            d.geom_editor.solidcraft.edit_feature = None;
            d.geom_editor.view2d.fitted = false;
            out.changed = true;
            out.discrete_commit = true;
            return;
        }
        "geom.new_1d" => {
            let mut a = convert::line1d("Curve1D", [0.0; 3], [1.0, 0.0, 0.0]);
            if let Some(sp) = a.mesh_spec.as_mut() {
                sp.preset = Some(MeshPreset::Medium);
            }
            add_and_select_asset(&mut d.project, &mut d.geom_editor, a);
            if let Some(aid) = d.geom_editor.selected_asset
                && let Some(gname) = d.project.geometry(aid).map(|g| g.name.clone())
            {
                let Doc { project, geom_editor, .. } = d;
                solidcraft_ui::switch_to_asset_part(&mut geom_editor.solidcraft, project, &gname, Some(aid), out);
                geom_editor.set_status(format!("Created 1D curve '{gname}' — edit curve parameters in inspector"));
            }
            d.geom_editor.stage = GeomEditorStage::SketchCad;
            d.geom_editor.selected_feature = Some(0);
            d.geom_editor.cad_feature_inspector_open = true;
            d.geom_editor.solidcraft.ribbon.active_tool = None;
            d.geom_editor.solidcraft.edit_feature = None;
            d.geom_editor.view3d.fitted = false;
            out.changed = true;
            out.discrete_commit = true;
            return;
        }
        "file.import" => {
            match d.geom_editor.stage {
                GeomEditorStage::AssemblyMaterials => dispatch_asm_cmd(cmd, d, out),
                GeomEditorStage::MeshingInterfaces => {
                    let (ch, dc) = trigger_import_dialog(ctx, &mut d.project, &mut d.geom_editor);
                    out.changed |= ch;
                    out.discrete_commit |= dc;
                    if ch && let Some(aid) = d.geom_editor.selected_asset
                        && let Some(gname) = d.project.geometry(aid).map(|g| g.name.clone())
                    {
                        let Doc { project, geom_editor, .. } = d;
                        solidcraft_ui::switch_to_asset_part(
                            &mut geom_editor.solidcraft,
                            project,
                            &gname,
                            Some(aid),
                            out,
                        );
                    }
                }
                GeomEditorStage::SketchCad => {
                    if let Some(st) = solidcraft_ui::dispatch_ribbon_cad_cmd(cmd, d, out) {
                        d.geom_editor.stage = st;
                    }
                    let Doc { project, geom_editor, .. } = d;
                    if solidcraft_ui::sync_solidcraft_to_asset(
                        &mut geom_editor.solidcraft,
                        project,
                        &mut geom_editor.selected_asset,
                    ) {
                        geom_editor.view_target = GeomViewTarget::Asset;
                        out.changed = true;
                        out.discrete_commit = true;
                    }
                }
            }
            return;
        }
        _ => {}
    }

    if cmd.starts_with("asm.") {
        d.geom_editor.stage = GeomEditorStage::AssemblyMaterials;
        dispatch_asm_cmd(cmd, d, out);
        return;
    }
    if cmd.starts_with("mesh.") {
        d.geom_editor.stage = GeomEditorStage::MeshingInterfaces;
        dispatch_mesh_cmd(ctx, cmd, d, out);
        return;
    }

    if try_add_omp_parametric_cmd(cmd, d, out) {
        return;
    }

    // If invoking a 3D solid CAD command while on a 2D/1D asset, start a fresh 3D CAD part first
    // so we never clobber the 2D sketch or 1D curve.
    if cmd.starts_with("solid.") {
        let on_non_3d = d.geom_editor.view_target == GeomViewTarget::Asset
            && d.geom_editor
                .selected_asset
                .and_then(|id| d.project.geometry(id))
                .is_some_and(|g| g.dim != GeomDim::D3);
        if on_non_3d {
            let Doc { project, geom_editor, .. } = d;
            solidcraft_ui::create_new_3d_cad_part(
                &mut geom_editor.solidcraft,
                project,
                &mut geom_editor.selected_asset,
                out,
            );
            d.geom_editor.reset_for_asset_switch();
        }
        d.geom_editor.view_target = GeomViewTarget::Asset;
        d.geom_editor.cad_feature_inspector_open = false;
    }

    if let Some(st) = solidcraft_ui::dispatch_ribbon_cad_cmd(cmd, d, out) {
        d.geom_editor.stage = st;
    }
    let Doc { project, geom_editor, .. } = d;
    if solidcraft_ui::sync_solidcraft_to_asset(
        &mut geom_editor.solidcraft,
        project,
        &mut geom_editor.selected_asset,
    ) {
        geom_editor.view_target = GeomViewTarget::Asset;
        out.changed = true;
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
            d.geom_editor.set_status("Adjust global element size in the Meshing inspector");
        }
        "mesh.refine" => {
            d.geom_editor.step = GeomStep::Meshing;
            d.geom_editor.pick_mode = GeomPickMode::None;
            if let Some(aid) = d.geom_editor.selected_asset
                && let Some(asset) = d.project.geometry_mut(aid)
            {
                let dim = asset.dim;
                let sp = asset.mesh_spec.get_or_insert_with(|| default_mesh_spec(dim));
                if sp.ext.sizing.is_none() {
                    sp.ext.sizing = Some(omp::fe::sizing::SizingSpec::default());
                }
                out.changed = true;
                out.discrete_commit = true;
            }
            d.geom_editor.set_status("Enabled curvature and proximity refinement in the Meshing inspector");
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
                d.geom_editor.set_status("Generating mesh to inspect element quality…");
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
pub fn geom_editor_window(ctx: &egui::Context, d: &mut Doc, open: &mut bool) {
    if !*open {
        d.geom_editor.cancel_jobs();
        d.geom_editor.interacting = false;
        // the part being edited goes back to its project asset when the editor closes
        if crate::app::solidcraft_ui::persist_cad_part(d, true) {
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
                let redo = !can_r
                    && (i.consume_shortcut(&K::new(M::COMMAND | M::SHIFT, Key::Z))
                        || i.consume_shortcut(&K::new(M::COMMAND, Key::Y)));
                let undo = !can_u && i.consume_shortcut(&K::new(M::COMMAND, Key::Z));
                (redo, undo)
            });
            if redo || undo {
                if crate::app::solidcraft_ui::persist_cad_part(d, true) {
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

        let out = editor_contents_impl(ui, d, false);
        changed = out.changed;
        discrete_commit = out.discrete_commit;
        select_comp_id = out.select_comp;
        // the CAD part's document follows its project asset (debounced while the pointer is down)
        if crate::app::solidcraft_ui::persist_cad_part(d, false) {
            changed = true;
            discrete_commit = true;
        }
        if d.geom_editor.solidcraft.has_pending_persist() {
            // retry when the pointer is released
            ui.ctx().request_repaint_after(Duration::from_millis(120));
        }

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
        let f = if resp.is_pointer_button_down_on() { v.widgets.active.bg_fill } else { v.widgets.hovered.bg_fill };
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
    let dark = ui.visuals().dark_mode;
    let (rect, resp) = ui.allocate_exact_size(vec2(46.0, GEOM_BAR_H), Sense::click());
    let hov = resp.hovered();
    let err_bg = theme::solid_error_bg(dark);
    if hov {
        let bg = if danger { err_bg } else { theme::hover_fill(dark) };
        ui.painter().rect_filled(rect, 0.0, bg);
    }
    let col = if hov && danger { theme::on_solid(err_bg) } else { theme::ink_primary(dark) };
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
                    crate::app::solidcraft_ui::trigger_convert_to_omp(d);
                }
                if right
                    .add(
                        egui::Button::new((icons::atom_sized(ic::SEARCH, 14.0), RichText::new("Commands").small()))
                            .frame_when_inactive(false),
                    )
                    .on_hover_text("Open the CAD command palette (Shift+K)")
                    .clicked()
                {
                    crate::app::solidcraft_ui::toggle_command_palette(d);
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
                .fill(theme::well_fill(dark))
                .corner_radius(theme::r_md())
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
                crate::app::solidcraft_ui::draw_part_selector(&mut left, d, out);
            } else {
                titlebar_vsep(&mut left);
            }

            // 3. Undo / Redo icon buttons (Stage 2–3 check project undo/redo only)
            let can_undo = if in_cad {
                d.can_undo_flag || crate::app::solidcraft_ui::can_cad_undo(d)
            } else {
                d.can_undo_flag
            };
            let can_redo = if in_cad {
                !d.redo.is_empty() || crate::app::solidcraft_ui::can_cad_redo(d)
            } else {
                !d.redo.is_empty()
            };
            let m = if MAC { "⌘" } else { "Ctrl+" };
            if titlebar_icon_button(&mut left, vec2(28.0, GEOM_BAR_H), can_undo, false, &format!("Undo ({m}Z)"), ic::UNDO).clicked() {
                if !(in_cad && crate::app::solidcraft_ui::trigger_cad_undo(d)) {
                    d.undo();
                }
            }
            if titlebar_icon_button(&mut left, vec2(28.0, GEOM_BAR_H), can_redo, false, &format!("Redo ({m}Y)"), ic::REDO).clicked() {
                if !(in_cad && crate::app::solidcraft_ui::trigger_cad_redo(d)) {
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
                Stroke::new(1.0, theme::border_subtle(dark)),
            );
        });
}

fn editor_contents_impl(ui: &mut egui::Ui, d: &mut Doc, embedded: bool) -> EditorOut {
    let dark = ui.visuals().dark_mode;
    if d.geom_editor.last_synced_dark != Some(dark) {
        theme::sync_solidcraft(dark);
        d.geom_editor.last_synced_dark = Some(dark);
    }

    let mut out = EditorOut { changed: false, discrete_commit: false, select_comp: None, renames: Vec::new() };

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

    // ---- Unified custom titlebar (detached window only; embedded mode uses the app's unified workflow ribbon)
    if !embedded {
        draw_geom_editor_titlebar(ui, d, &mut out);
    }

    // Render Export dialog / background progress badge (accessible from any Geometry Editor 3D stage)
    let preview_vis = d.preview.as_ref().map(|p| p.visuals.as_slice()).unwrap_or(&[]);
    d.geom_editor.render_export.show_project_preview(ui.ctx(), &d.project, preview_vis, &d.geom_editor.view3d);

    // ---- Unified SolidCraft CAD host initialization & reconciliation (NO synthetic ParametricBracket)
    {
        let Doc { project, geom_editor, geom_rev, .. } = d;
        geom_editor.solidcraft.init_from_model(project, geom_editor.selected_asset, geom_editor.cad.selected_asm);
        if geom_editor.solidcraft.reconcile_rev(project, *geom_rev) {
            geom_editor.view3d.fitted = false;
        }
        geom_editor.solidcraft.refresh_cache();
        geom_editor.view3d.ext_nav = true;

        // Keep SolidCraft host synchronized when `selected_asset` changed externally (e.g. "Edit geometry…" or drop)
        if geom_editor.view_target == GeomViewTarget::Asset {
            let cur_asset = geom_editor.selected_asset;
            if !geom_editor.solidcraft.bound_init {
                geom_editor.solidcraft.bound_init = true;
                geom_editor.solidcraft.bound_seen = cur_asset;
            } else if geom_editor.solidcraft.bound_seen != cur_asset {
                geom_editor.solidcraft.bound_seen = cur_asset;
                if let Some(id) = cur_asset
                    && let Some(name) = project.geometry(id).map(|g| g.name.clone())
                {
                    solidcraft_ui::switch_to_asset_part(
                        &mut geom_editor.solidcraft,
                        project,
                        &name,
                        Some(id),
                        &mut out,
                    );
                    geom_editor.view3d.fitted = false;
                } else if cur_asset.is_none() {
                    solidcraft_ui::switch_to_asset_part(
                        &mut geom_editor.solidcraft,
                        project,
                        "Part1",
                        None,
                        &mut out,
                    );
                    geom_editor.view3d.fitted = false;
                }
            }
        }
    }

    // Auto-select Assembly if no geometries exist and assemblies do, or build Model 3D preview automatically
    // when neither geometries nor assemblies nor SolidCraft features exist (e.g. Chrono rigid-body demos).
    if d.geom_editor.view_target == GeomViewTarget::Asset
        && d.geom_editor.selected_asset.is_none()
        && d.geom_editor.solidcraft.host.features().is_empty()
        && !d.project.assemblies.is_empty()
    {
        d.geom_editor.view_target = GeomViewTarget::Assembly;
    }

    let showing_full_preview = d.geom_editor.view_target == GeomViewTarget::ModelPreview
        || (d.geom_editor.view_target == GeomViewTarget::Asset
            && d.geom_editor.selected_asset.is_none()
            && d.geom_editor.solidcraft.host.features().is_empty()
            && d.project.assemblies.is_empty());

    if showing_full_preview || d.geom_editor.show_model_preview {
        d.ensure_preview();
        if d.preview_rx.is_some() || (d.preview.is_none() && d.changed_at.is_some()) {
            ui.ctx().request_repaint_after(Duration::from_millis(120));
        }
    }
    sync_model_preview_mode(&mut d.geom_editor, d.preview.as_ref(), d.preview_rev, showing_full_preview);

    // ---- 1. Keyboard shortcuts, Command Palette & detached CAD top ribbon
    let mut jump_to_stage: Option<GeomEditorStage> = None;
    let active_asset_dim = d
        .geom_editor
        .selected_asset
        .and_then(|id| d.project.geometry(id))
        .map(|g| g.dim)
        .unwrap_or(GeomDim::D3);
    let allow_cad_shortcuts = d.geom_editor.stage == GeomEditorStage::SketchCad
        && d.geom_editor.view_target == GeomViewTarget::Asset
        && active_asset_dim == GeomDim::D3;
    solidcraft_ui::process_cad_shortcuts_and_palette(ui.ctx(), d, &mut out, allow_cad_shortcuts, &mut jump_to_stage);
    if !embedded && d.geom_editor.stage == GeomEditorStage::SketchCad {
        solidcraft_ui::draw_detached_cad_ribbon(ui, d, &mut out, &mut jump_to_stage);
    }

    // ---- 2. Bottom feature history timeline (shown for 3D SolidCraft/CAD stage; no redundant part switcher)
    let show_timeline = d.geom_editor.view_target == GeomViewTarget::Asset
        && active_asset_dim == GeomDim::D3
        && (d.geom_editor.stage == GeomEditorStage::SketchCad || !d.geom_editor.solidcraft.host.features().is_empty());
    if show_timeline {
        solidcraft_ui::draw_bottom_timeline_bar(ui, d, &mut out, embedded, &mut jump_to_stage);
    }

    // ---- 3. Prepare active GeometryAsset evaluation & meshing workers (runs continuously across all stages)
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

        // Sync selected_iface & selected_feature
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

        let eval_res = if !asset.features.is_empty() {
            poll_or_start_eval(ui.ctx(), &mut d.geom_editor, asset, &d.project.geometries, &env, eval_hash)
        } else {
            None
        };

        let want_mesh = d.geom_editor.stage == GeomEditorStage::MeshingInterfaces
            && (d.geom_editor.step == GeomStep::Meshing || d.geom_editor.node_edit);
        let mesh_res = if want_mesh && !asset.features.is_empty() {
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

    let is_solidcraft_backed = asset_opt
        .as_ref()
        .map(|a| a.dim == GeomDim::D3 && solidcraft_ui::asset_has_solidcraft(&d.geom_editor.solidcraft, &d.project, &a.name))
        .unwrap_or(true);

    // ---- 4. Unified Right-Docked CAD Inspector Panel (routes cleanly by stage & active tool/feature)
    let mut actions: Vec<InspectorAction> = Vec::new();
    let has_sc_tool = d.geom_editor.solidcraft.ribbon.active_tool.is_some();
    let has_sc_edit = d.geom_editor.solidcraft.edit_feature.is_some();
    let has_omp_feat_insp = d.geom_editor.cad_feature_inspector_open && asset_opt.is_some() && !is_solidcraft_backed;

    let show_right_inspector = match d.geom_editor.stage {
        GeomEditorStage::SketchCad => has_sc_tool || has_sc_edit || has_omp_feat_insp,
        GeomEditorStage::AssemblyMaterials | GeomEditorStage::MeshingInterfaces => true,
    };

    if show_right_inspector {
        let max_insp_w = (ui.ctx().content_rect().width() * 0.42).clamp(260.0, 440.0);
        let insp_id = if embedded { "omp_solidcraft_inspector_emb" } else { "omp_solidcraft_inspector" };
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
            .show(ui, |ui| {
                match d.geom_editor.stage {
                    GeomEditorStage::SketchCad => {
                        if has_sc_tool && !has_sc_edit {
                            d.geom_editor.solidcraft.inspector_tab = 0;
                        } else if !has_sc_tool && has_sc_edit {
                            d.geom_editor.solidcraft.inspector_tab = 1;
                        }
                        ui.horizontal(|ui| {
                            if has_sc_tool && has_sc_edit {
                                if ui
                                    .selectable_label(
                                        d.geom_editor.solidcraft.inspector_tab == 0,
                                        RichText::new("Tool").strong(),
                                    )
                                    .clicked()
                                {
                                    d.geom_editor.solidcraft.inspector_tab = 0;
                                }
                                if ui
                                    .selectable_label(
                                        d.geom_editor.solidcraft.inspector_tab == 1,
                                        RichText::new("Edit feature").strong(),
                                    )
                                    .clicked()
                                {
                                    d.geom_editor.solidcraft.inspector_tab = 1;
                                }
                            } else if let Some(tid) = &d.geom_editor.solidcraft.ribbon.active_tool {
                                ui.label(RichText::new(format!("Tool · {tid}")).strong());
                            } else if let Some(eid) = d.geom_editor.solidcraft.edit_feature {
                                let title = d
                                    .geom_editor
                                    .solidcraft
                                    .host
                                    .features()
                                    .into_iter()
                                    .find(|f| f.id == eid)
                                    .map(|f| format!("Edit · {} ({})", f.name, f.kind))
                                    .unwrap_or_else(|| "Edit feature".into());
                                ui.label(RichText::new(title).strong());
                            } else if let Some(ref asset) = asset_opt {
                                let (tag, col) = theme::dim_badge(asset.dim, dark);
                                ui.label(RichText::new(tag).monospace().strong().color(col));
                                let ftitle = d
                                    .geom_editor
                                    .selected_feature
                                    .and_then(|i| asset.features.get(i))
                                    .map(|f| {
                                        if f.name.trim().is_empty() {
                                            geom_op_name(&f.shape).to_string()
                                        } else {
                                            f.name.clone()
                                        }
                                    })
                                    .unwrap_or_else(|| asset.name.clone());
                                ui.label(RichText::new(format!("Feature · {ftitle}")).strong());
                            }
                            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                                if icons::tool_button(ui, ic::CLOSE, 13.0, "Close inspector").clicked() {
                                    if has_sc_tool && d.geom_editor.solidcraft.inspector_tab == 0 {
                                        d.geom_editor.solidcraft.ribbon.active_tool = None;
                                    } else if has_sc_edit {
                                        d.geom_editor.solidcraft.edit_feature = None;
                                    } else {
                                        d.geom_editor.cad_feature_inspector_open = false;
                                    }
                                }
                            });
                        });
                        ui.separator();
                        egui::ScrollArea::vertical()
                            .id_salt(if embedded { "omp_sc_inspector_scroll_emb" } else { "omp_sc_inspector_scroll" })
                            .auto_shrink([false, false])
                            .show(ui, |ui| {
                                if has_sc_tool || has_sc_edit {
                                    solidcraft_ui::draw_cad_inspector_body(ui, d, &mut out, dark);
                                } else if let Some(ref mut asset) = asset_opt {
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
                        viewkit::section_header(ui, "Assembly, joints, and materials", None);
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
                                    // Optional Nastran / Abaqus deck apply banner for volume imports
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
                                } else {
                                    ui.label(
                                        RichText::new(
                                            "No geometry asset selected. Create a 3D part, 2D sketch, 1D curve, or import CAD/mesh to define interfaces and generate a mesh.",
                                        )
                                        .small()
                                        .weak(),
                                    );
                                    ui.add_space(6.0);
                                    ui.horizontal_wrapped(|ui| {
                                        if ui.small_button("+ New 3D part").clicked() {
                                            ui.ctx().data_mut(|m| {
                                                m.insert_temp(
                                                    egui::Id::unique("omp_cad_cmd"),
                                                    "geom.new_3d".to_string(),
                                                );
                                            });
                                        }
                                        if ui.small_button("+ New 2D sketch").clicked() {
                                            ui.ctx().data_mut(|m| {
                                                m.insert_temp(
                                                    egui::Id::unique("omp_cad_cmd"),
                                                    "geom.new_2d".to_string(),
                                                );
                                            });
                                        }
                                        if ui.small_button("Import…").clicked() {
                                            ui.ctx().data_mut(|m| {
                                                m.insert_temp(
                                                    egui::Id::unique("omp_cad_cmd"),
                                                    "file.import".to_string(),
                                                );
                                            });
                                        }
                                    });
                                }
                            });
                    }
                }
            });
    }

    // ---- 5. Single Continuous Central Viewport (3D SolidCraft / Evaluated Asset / FE Mesh / Assembly / Model Preview, or 2D Sketch Canvas)
    let free_left = if embedded {
        ui.ctx()
            .data(|m| m.get_temp::<egui::Rect>(egui::Id::unique("omp_free_canvas_rect")))
            .map(|r| r.left())
    } else {
        None
    };
    let mut viewport_rect = ui.available_rect_before_wrap();
    let show_asm_viewport = d.geom_editor.view_target == GeomViewTarget::Assembly
        || (d.geom_editor.stage == GeomEditorStage::AssemblyMaterials
            && !d.project.assemblies.is_empty()
            && d.geom_editor.solidcraft.cached_bodies.is_empty());

    let asm_overlays = if show_asm_viewport
        || (d.geom_editor.stage == GeomEditorStage::AssemblyMaterials && !d.project.assemblies.is_empty())
    {
        Some(assembly_viewport_overlays(d, dark))
    } else {
        None
    };

    egui::CentralPanel::default().frame(egui::Frame::NONE).show(ui, |ui| {
        viewport_rect = geom_nav::viewport_rect(ui);

        // 5a. 2D GeometryAsset: embedded 2D orthographic sketch & mesh canvas inside the same unified stage
        if d.geom_editor.view_target == GeomViewTarget::Asset
            && let Some(ref mut asset) = asset_opt
            && asset.dim == GeomDim::D2
        {
            let dc = viewport_2d(ui, asset, &mut d.geom_editor, &env, &eval_res, &mesh_res);
            out.discrete_commit |= dc;
            return;
        }

        // 5b. 3D/1D FE Mesh viewport (when in Mesh stage Meshing step with a valid mesh)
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

        // 5c. 3D/1D Evaluated OMP GeometryAsset viewport (for OMP parametric/imported assets OR Mesh/Interface picking)
        let use_eval_viewport = d.geom_editor.view_target == GeomViewTarget::Asset
            && asset_opt.as_ref().is_some_and(|a| !a.features.is_empty())
            && (!is_solidcraft_backed
                || d.geom_editor.stage == GeomEditorStage::MeshingInterfaces
                || d.geom_editor.pick_mode != GeomPickMode::None);
        if use_eval_viewport && let Some(ref mut asset) = asset_opt {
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

        // 5d. Unified SolidCraft 3D / Assembly / Model Preview / Empty State viewport
        let Doc { project, geom_editor, preview: model_preview, preview_rx, .. } = d;
        let show_preview_layer = showing_full_preview || geom_editor.show_model_preview;
        let active_preview = show_preview_layer.then_some(model_preview.as_ref()).flatten();
        let has_preview_geom = active_preview.is_some_and(|p| !p.visuals.is_empty() || !p.cfd.edges.is_empty());
        let has_sc_geom = !geom_editor.solidcraft.cached_bodies.is_empty()
            && geom_editor.view_target == GeomViewTarget::Asset
            && geom_editor.solidcraft.cached_preview.is_some();
        let (asm_surfaces, asm_j_lines, asm_j_pts, asm_bounds) =
            asm_overlays.unwrap_or_else(|| (Vec::new(), Vec::new(), Vec::new(), None));
        let has_asm_geom = show_asm_viewport && !asm_surfaces.is_empty();

        if !has_sc_geom && !has_asm_geom && !has_preview_geom {
            if showing_full_preview && preview_rx.is_some() {
                ui.centered_and_justified(|ui| {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(RichText::new("Building 3D model preview…").weak());
                    });
                });
            } else {
                viewkit::empty_state(
                    ui,
                    ic::CUBE,
                    "No geometry in this model yet",
                    "Start a sketch (S), add a primitive from Create, or import CAD/mesh.",
                );
            }
            return;
        }

        let sc = &mut geom_editor.solidcraft;
        let view3d = &mut geom_editor.view3d;
        let primary_bounds = if has_sc_geom {
            sc.bounds
        } else if has_asm_geom {
            asm_bounds
        } else {
            None
        };
        let nav_bounds = if has_preview_geom {
            union_bounds(primary_bounds, geom_editor.preview_bounds)
        } else {
            primary_bounds
        };
        if (geom_editor.fit_requested || !view3d.fitted)
            && let Some(b) = nav_bounds
        {
            geom_nav::fit(view3d, b);
            geom_editor.fit_requested = false;
        }

        let rect = viewport_rect;
        let sel_faces: Vec<u32> = if has_sc_geom {
            sc.body_faces.get(sc.selected_body).map(|&(a, b)| (a..b).collect()).unwrap_or_default()
        } else {
            Vec::new()
        };
        let sel_bounds = if has_sc_geom {
            sc.cached_bodies.get(sc.selected_body).map(|b| (b.bbox_min_m, b.bbox_max_m))
        } else {
            None
        };
        geom_nav::begin(ui, view3d, &mut sc.nav, rect, nav_bounds, false);
        let gizmo_hit = if has_sc_geom
            && sc.gizmo_on
            && let Some((gname, gc)) = sc.cached_bodies.get(sc.selected_body).map(|b| (b.name.clone(), b.centroid_m))
            && !sc.hidden_bodies.contains(&gname)
        {
            geom_nav::gizmo_update(ui, view3d, &mut sc.nav, rect, gc).map(|hit| (gname, hit))
        } else {
            None
        };

        let app = omp::materials::resolve_appearance(&project.materials, &sc.material_id);
        let alpha = (app.opacity.clamp(0.15, 1.0) * 255.0).round() as u8;
        let base_color = Color32::from_rgba_unmultiplied(app.color[0], app.color[1], app.color[2], alpha);

        let sf = sc.ribbon.select_filters;
        let pick_mode = if !has_sc_geom {
            None
        } else if sf.faces || sf.bodies {
            Some(PickEntityKind::Face)
        } else if sf.edges {
            Some(PickEntityKind::Edge)
        } else if sf.vertices {
            Some(PickEntityKind::Vertex)
        } else {
            None
        };

        let mut ev = {
            let cad_prev = if has_sc_geom {
                sc.cached_preview.as_ref().map(|preview| CadPreview {
                    mesh: preview,
                    base_color,
                    face_colors: &[],
                    highlight_faces: &sel_faces,
                    highlight_edges: &[],
                    highlight_vertices: &[],
                    pick_mode,
                    show_edges: sf.edges,
                    show_vertices: sf.vertices,
                })
            } else {
                None
            };
            let mut lines3d = Vec::new();
            let mut surfaces = Vec::new();
            let mut points = Vec::new();
            if has_sc_geom && sc.origin_visible {
                solidcraft_ui::append_origin_guides_pub(sc, nav_bounds, dark, &mut lines3d, &mut points);
            }
            if has_asm_geom {
                surfaces.extend(asm_surfaces);
            }
            if show_asm_viewport || geom_editor.stage == GeomEditorStage::AssemblyMaterials {
                lines3d.extend(asm_j_lines);
                points.extend(asm_j_pts);
            }
            if let Some(p) = active_preview {
                append_model_preview_cfd(p, dark, &mut lines3d, &mut surfaces);
            }
            let empty_snap = Snapshot::default();
            let (vis_slice, snap_ref, extra_bounds) = if let Some(p) = active_preview {
                (p.visuals.as_slice(), &p.snap, p.cfd.bounds)
            } else {
                (&[][..], &empty_snap, None)
            };
            let opts = DrawOpts {
                cad_preview: cad_prev.as_ref(),
                lines3d,
                surfaces,
                points,
                bounds: extra_bounds.or(nav_bounds),
                hint: Some(String::new()),
                ..Default::default()
            };
            if showing_full_preview {
                view3d.apply_project_materials(project);
            }
            view3d.show(ui, vis_slice, snap_ref, &opts)
        };
        if has_sc_geom {
            geom_nav::gizmo_draw(ui, &mut sc.nav, rect);
        }
        geom_nav::finish(ui, view3d, &mut sc.nav, rect, nav_bounds, sel_bounds.or(primary_bounds));
        if sc.nav.claimed() {
            ev.clicked = None;
            ev.clicked_sub = None;
            ev.clicked_empty = false;
        }
        if has_sc_geom
            && (sf.bodies || sf.faces)
            && let Some(sub) = ev.clicked_sub
            && sub.kind == PickEntityKind::Face
            && let Some(bi) = sc.body_faces.iter().position(|&(a, b)| sub.index >= a && sub.index < b)
        {
            sc.selected_body = bi;
        }
        if let Some((gname, (axis, dm))) = gizmo_hit {
            let mut t = [0.0f64; 3];
            t[axis] = dm * M_TO_MM;
            sc.run(
                "solid.move",
                json!({ "bodies": [gname.clone()], "translate": t, "copy": false }),
                format!("Moved '{gname}' by {:.2} mm along {}", t[axis], ["X", "Y", "Z"][axis]),
            );
            if solidcraft_ui::sync_solidcraft_to_asset(sc, project, &mut geom_editor.selected_asset) {
                out.changed = true;
            }
        }

        let (status_txt, status_err) = if !geom_editor.status.is_empty() {
            (geom_editor.status.as_str(), false)
        } else if geom_editor.stage == GeomEditorStage::AssemblyMaterials && !geom_editor.cad.asm_status.is_empty() {
            (geom_editor.cad.asm_status.as_str(), false)
        } else {
            (sc.status_msg.as_str(), sc.status_is_err)
        };
        solidcraft_ui::draw_viewport_status_pills(
            ui,
            rect,
            free_left,
            status_txt,
            status_err,
            sc.ribbon.last_shortcut.as_deref(),
            view3d.perf_rect,
            dark,
        );
    });

    // ---- 6. Write back edited GeometryAsset BEFORE drawing the floating Model Tree
    if let (Some(aid), Some(asset), Some(before)) = (active_asset_id, asset_opt, asset_before) {
        if asset != before {
            if let Some(slot) = d.project.geometry_mut(aid) {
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

    // ---- 7. Unified Floating Model Tree (top-left over viewport, with Geometry Switcher dropdown)
    let mut pending_cmds: Vec<String> = Vec::new();
    solidcraft_ui::draw_unified_floating_tree(
        ui.ctx(),
        viewport_rect,
        free_left,
        embedded,
        d,
        &mut out,
        &mut jump_to_stage,
        &mut pending_cmds,
        dark,
    );
    for cmd in pending_cmds {
        if cmd.starts_with("geom.") || cmd == "file.import" || cmd.starts_with("asm.") || cmd.starts_with("mesh.") {
            dispatch_embedded_cmd(ui.ctx(), &cmd, d, &mut out);
        } else {
            solidcraft_ui::run_tree_cad_command(cmd, d, &mut out, &mut jump_to_stage);
        }
    }

    // ---- 8. Confirmation modals (Convert to OMP Model for CAD & Assembly)
    solidcraft_ui::show_convert_dialog_for_doc(ui.ctx(), d, &mut out);
    show_assembly_convert_modal(ui.ctx(), d, &mut out);

    if let Some(st) = jump_to_stage {
        d.geom_editor.stage = st;
    }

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
