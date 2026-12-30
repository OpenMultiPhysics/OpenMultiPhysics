//! Geometry Editor left rail: import trigger, delete modal, and Used-by links.

use super::start_import_read;
use super::state::*;
use crate::app::cad_workspace;
use crate::app::icons;
use crate::app::theme;
use eframe::egui::{self, RichText, vec2};
use eframe::egui_wgpu::RenderState;
use omp::geom::sync::{sync_geom_ref, sync_geometries};
use omp::geom::{GeomDim, GeomRef};
use omp::library;
use omp::model::{Component, Project};

/// Extensions that carry no unit header and prompt for `mm` / `cm` / `m` / `in` before import.
const UNITLESS_EXTS: &[&str] = &["stl", "obj", "ply", "dxf", "csv"];
/// CAD / mesh extensions with explicit units or handled directly by SolidCraft.
const SC_CAD_EXTS: &[&str] = &["step", "stp", "iges", "igs", "fcstd", "3dm"];
const SC_UNIT_MESH_EXTS: &[&str] = &["3mf", "glb", "gltf"];
const SC_UNITLESS_MESH_EXTS: &[&str] = &["stl", "obj", "ply"];

/// Unified file-picker import routed by file extension (rather than active Geometry stage).
/// Unitless formats (`STL`, `OBJ`, `PLY`, `DXF`, `CSV`) open the unit-scale confirmation modal so
/// Design and Interfaces/Mesh never silently differ by 1000x.
pub(crate) fn trigger_unified_import_dialog(
    ctx: &egui::Context,
    project: &mut Project,
    st: &mut GeomEditorState,
    render_state: Option<&RenderState>,
) -> (bool, bool) {
    let Some(path) = rfd::FileDialog::new()
        .add_filter(
            "All supported geometry",
            &[
                "step", "stp", "iges", "igs", "fcstd", "3dm", "brep", "brp", "3mf", "glb", "gltf", "stl", "obj",
                "ply", "dxf", "msh", "inp", "node", "ele", "bdf", "nas", "dat", "csv",
            ],
        )
        .add_filter("CAD", &["step", "stp", "iges", "igs", "fcstd", "3dm", "brep", "brp"])
        .add_filter("Meshes / Drawings / Points", &["3mf", "glb", "gltf", "stl", "obj", "ply", "dxf", "csv"])
        .add_filter("Solver decks & FE meshes", &["msh", "inp", "node", "ele", "bdf", "nas", "dat"])
        .pick_file()
    else {
        return (false, false);
    };
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_lowercase();
    let has_wgpu = render_state.is_some();

    if UNITLESS_EXTS.contains(&ext.as_str()) {
        let dest = if ext == "dxf" && has_wgpu {
            ImportDest::CadDxf
        } else if SC_UNITLESS_MESH_EXTS.contains(&ext.as_str())
            && has_wgpu
            && matches!(st.stage, GeomEditorStage::SketchCad | GeomEditorStage::AssemblyMaterials)
        {
            ImportDest::CadMesh
        } else {
            ImportDest::GeomAsset
        };
        st.pending_unit_import = Some(PendingUnitImport {
            path,
            unit: ImportUnit::Mm,
            dest,
            embed: st.embed_imports,
        });
        return (false, false);
    }

    if (SC_CAD_EXTS.contains(&ext.as_str()) || SC_UNIT_MESH_EXTS.contains(&ext.as_str())) && has_wgpu {
        match cad_workspace::import_path_into_cad(st, project, &path, render_state, None) {
            Ok(true) => return (true, true),
            Ok(false) => return (false, false),
            Err(e) => {
                st.cad_ui.set_status(format!("Import failed: {e}"), crate::app::viewkit::Severity::Error);
                return (false, false);
            }
        }
    }

    // BREP, solver decks, FE meshes, or non-wgpu fallback -> GeometryAsset
    import_geom_asset_with_scale(ctx, project, st, path, st.embed_imports, 1.0)
}

pub(crate) fn import_geom_asset_with_scale(
    ctx: &egui::Context,
    project: &mut Project,
    st: &mut GeomEditorState,
    path: std::path::PathBuf,
    embed: bool,
    scale: f64,
) -> (bool, bool) {
    if embed {
        start_import_read(ctx, st, ImportTarget::NewAsset { path, embed: true, scale });
        (false, false)
    } else {
        let is_2d_mesh = detect_mesh_file_dim(&path, None) == Some(GeomDim::D2);
        let asset = build_imported_asset_scaled(&path, project, None, scale);
        add_and_select_asset(project, st, asset);
        if is_2d_mesh {
            st.set_status_as(
                crate::app::viewkit::Severity::Warn,
                format!(
                    "Imported '{}' (2D elements detected; loaded under D3 VolumeImport with meshing enabled)",
                    path.display()
                ),
            );
        } else {
            st.set_status(format!("Imported '{}'", path.display()));
        }
        note_deck_import(project, st, &path);
        (true, true)
    }
}

/// Modal asking for the unit (`mm` / `cm` / `m` / `in`) of a unitless geometry file
/// (`STL`, `OBJ`, `PLY`, `DXF`, `CSV`) before importing it.
pub(crate) fn show_unit_import_modal(
    ctx: &egui::Context,
    project: &mut Project,
    st: &mut GeomEditorState,
    render_state: Option<&RenderState>,
) -> (bool, bool) {
    let Some(mut pending) = st.pending_unit_import.take() else {
        return (false, false);
    };
    let mut confirmed = false;
    let mut cancelled = false;
    let fname = pending
        .path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file")
        .to_string();
    let title = format!("Import unit for '{fname}'");
    let closed = crate::app::detach::styled_modal(ctx, "geom_unit_import_modal", &title, 380.0, |ui| {
        ui.label("This file format does not declare its length unit. Choose the unit used in the file:");
        ui.add_space(6.0);
        egui::ComboBox::from_id_salt("geom_unit_import_combo")
            .selected_text(pending.unit.label())
            .width(210.0)
            .show_ui(ui, |ui| {
                for u in ImportUnit::ALL {
                    ui.selectable_value(&mut pending.unit, u, u.label());
                }
            });
        let scale_note = match pending.dest {
            ImportDest::CadDxf => format!("Scale to CAD millimetres: ×{}", pending.unit.scale_to_mm()),
            ImportDest::CadMesh => format!("Sent to CAD as '{}'", pending.unit.short_name()),
            ImportDest::GeomAsset => format!("Scale to SI metres: ×{}", pending.unit.scale_to_m()),
        };
        ui.add_space(4.0);
        ui.label(RichText::new(scale_note).small().weak());
        if matches!(pending.dest, ImportDest::GeomAsset) {
            ui.checkbox(&mut pending.embed, "Embed file in project");
        }
        ui.add_space(10.0);
        ui.horizontal(|ui| {
            let dark = ui.visuals().dark_mode;
            let bg = theme::solid_accent_bg(dark);
            let fg = theme::on_solid(bg);
            if ui.add(egui::Button::new(theme::semibold("Import").color(fg)).fill(bg)).clicked() {
                confirmed = true;
            }
            if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                cancelled = true;
            }
        });
    });
    if closed {
        cancelled = true;
    }
    if confirmed {
        match pending.dest {
            ImportDest::CadMesh => {
                match cad_workspace::import_path_into_cad(
                    st,
                    project,
                    &pending.path,
                    render_state,
                    Some(pending.unit.short_name()),
                ) {
                    Ok(true) => return (true, true),
                    Ok(false) => return (false, false),
                    Err(e) => {
                        st.cad_ui.set_status(format!("Import failed: {e}"), crate::app::viewkit::Severity::Error);
                        return (false, false);
                    }
                }
            }
            ImportDest::CadDxf => {
                match cad_workspace::import_dxf_into_cad(
                    st,
                    project,
                    &pending.path,
                    render_state,
                    pending.unit.scale_to_mm(),
                ) {
                    Ok(true) => return (true, true),
                    Ok(false) => return (false, false),
                    Err(e) => {
                        st.cad_ui.set_status(format!("DXF import failed: {e}"), crate::app::viewkit::Severity::Error);
                        return (false, false);
                    }
                }
            }
            ImportDest::GeomAsset => {
                return import_geom_asset_with_scale(
                    ctx,
                    project,
                    st,
                    pending.path,
                    pending.embed,
                    pending.unit.scale_to_m(),
                );
            }
        }
    }
    if !cancelled {
        st.pending_unit_import = Some(pending);
    }
    (false, false)
}

#[derive(Clone, Default)]
struct PendingBindOverwrite {
    comp_id: u32,
    comp_name: String,
    asset_id: u32,
    dropped: usize,
}

fn dropped_geom_connections_for_bind(project: &Project, comp: &Component, next_asset: u32) -> usize {
    let mut sim = comp.clone();
    sim.geom = Some(GeomRef { asset_id: next_asset, region: None, profile: None, interfaces: Vec::new() });
    if let Some(ref mut gr) = sim.geom
        && let Some(asset) = project.geometry(gr.asset_id)
    {
        sync_geom_ref(asset, &sim.kind, &sim.params, gr);
    }
    let next_ifaces: std::collections::HashSet<String> =
        library::interfaces_of(&sim).into_iter().map(|i| i.name).collect();
    project
        .connections
        .iter()
        .filter(|cn| {
            (cn.a.comp == comp.id && !next_ifaces.contains(&cn.a.interface))
                || (cn.b.comp == comp.id && !next_ifaces.contains(&cn.b.interface))
        })
        .count()
}

/// Compact "Used by" pills + one-click "+ Bind to component…" menu for a geometry asset,
/// embedded inside the unified floating Model Tree and inspector.
pub(crate) fn used_by_and_bind_ui(
    ui: &mut egui::Ui,
    project: &mut Project,
    st: &mut GeomEditorState,
    sel_id: u32,
) -> (bool, bool, Option<u32>) {
    let mut changed = false;
    let mut discrete = false;
    let mut select_comp = None;
    let dark = ui.visuals().dark_mode;

    ui.label(RichText::new("Used by:").strong().small());
    let consumers = asset_consumers(project, sel_id);
    let usage = project.geometry_usage(sel_id);
    if consumers.is_empty() && usage.profile_assets.is_empty() {
        ui.label(RichText::new("Unused — bind to a component below.").small().weak());
    } else {
        ui.horizontal_wrapped(|ui| {
            ui.spacing_mut().item_spacing = vec2(4.0, 4.0);
            for (cid, kind, cname, in_active) in &consumers {
                let btn = egui::Button::new((icons::atom_sized(icons::kind(kind), 13.0), RichText::new(cname).small()));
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
                if ui.add(btn).on_hover_text("3D asset referencing this 2D profile — click to open").clicked() {
                    st.select_asset(project, *aid);
                }
            }
        });
    }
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
                    let lbl = if *already { format!("{cname} ({kind}) (bound)") } else { format!("{cname} ({kind})") };
                    if ui.add_enabled(!*already, egui::Button::new(lbl)).clicked() {
                        bind_cid = Some(*cid);
                        ui.close();
                    }
                }
            }
        });
        let confirm_id = egui::Id::unique(("geom_left_rail_bind_confirm", sel_id));
        if let Some(cid) = bind_cid
            && let Some(c) = project.components.iter().find(|c| c.id == cid)
        {
            let dropped = if c.geom.is_some() {
                dropped_geom_connections_for_bind(project, c, sel_id)
            } else {
                0
            };
            if dropped > 0 {
                ui.ctx().data_mut(|d| {
                    d.insert_temp(
                        confirm_id,
                        PendingBindOverwrite {
                            comp_id: cid,
                            comp_name: c.name.clone(),
                            asset_id: sel_id,
                            dropped,
                        },
                    );
                });
            } else if let Some(c) = project.comp_mut(cid) {
                let cname = c.name.clone();
                c.geom = Some(GeomRef { asset_id: sel_id, region: None, profile: None, interfaces: Vec::new() });
                sync_geometries(project);
                st.set_status(format!("Bound geometry to '{cname}'"));
                changed = true;
                discrete = true;
            }
        }
        if let Some(pending) = ui.ctx().data(|d| d.get_temp::<PendingBindOverwrite>(confirm_id)) {
            let mut close_modal = false;
            let closed = crate::app::detach::styled_modal(
                ui.ctx(),
                ("geom_left_rail_bind_modal", sel_id, pending.comp_id),
                "Confirm geometry rebind",
                420.0,
                |ui| {
                    ui.label(format!(
                        "Rebinding '{}' to this geometry will drop {}. Continue?",
                        pending.comp_name,
                        crate::app::viewkit::plural(pending.dropped, "wired connection")
                    ));
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        let warn_bg = theme::solid_error_bg(dark);
                        let warn_fg = theme::on_solid(warn_bg);
                        if ui.add(egui::Button::new(theme::semibold("Rebind").color(warn_fg)).fill(warn_bg)).clicked() {
                            if let Some(c) = project.comp_mut(pending.comp_id) {
                                c.geom = Some(GeomRef {
                                    asset_id: pending.asset_id,
                                    region: None,
                                    profile: None,
                                    interfaces: Vec::new(),
                                });
                                sync_geometries(project);
                                st.set_status(format!("Rebound geometry on '{}'", pending.comp_name));
                                changed = true;
                                discrete = true;
                            }
                            close_modal = true;
                        }
                        if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                            close_modal = true;
                        }
                    });
                },
            );
            if closed || close_modal {
                ui.ctx().data_mut(|d| d.remove_temp::<PendingBindOverwrite>(confirm_id));
            }
        }
    }
    (changed, discrete, select_comp)
}

pub(crate) fn show_delete_modal(ctx: &egui::Context, project: &mut Project, st: &mut GeomEditorState) -> bool {
    if let Some(pending) = st.pending_cad_delete.take() {
        let mut confirmed = false;
        let mut cancelled = false;
        let modal_title = format!("Delete CAD document '{}'?", pending.name);
        let closed = crate::app::detach::styled_modal(
            ctx,
            ("confirm_delete_cad_doc", pending.doc_id.as_str()),
            &modal_title,
            420.0,
            |ui| {
                let dark = ui.visuals().dark_mode;
                if pending.linked_geoms.is_empty() {
                    ui.label("This CAD document has no linked geometries and will be removed.");
                } else {
                    ui.label(format!(
                        "Deleting this CAD document will remove {}, unbind {}, and remove {}.",
                        crate::app::viewkit::plural(pending.linked_geoms.len(), "linked geometry asset"),
                        crate::app::viewkit::plural(pending.bound_comps, "component"),
                        crate::app::viewkit::plural(pending.conn_count, "connection")
                    ));
                }
                ui.add_space(10.0);
                ui.horizontal(|ui| {
                    let err_bg = theme::solid_error_bg(dark);
                    let err_fg = theme::on_solid(err_bg);
                    if ui.add(egui::Button::new(theme::semibold("Delete").color(err_fg)).fill(err_bg)).clicked() {
                        confirmed = true;
                    }
                    if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                        cancelled = true;
                    }
                });
            },
        );
        if closed {
            cancelled = true;
        }
        if confirmed {
            for aid in &pending.linked_geoms {
                let _ = project.remove_geometry(*aid);
            }
            project.cad_documents.retain(|c| c.id != pending.doc_id);
            if st.embedded_doc_id.as_deref() == Some(pending.doc_id.as_str()) {
                st.embedded_doc_id = None;
                st.embedded_cad = None;
                st.cad_ui.synced_rev = None;
                st.cad_ui.invalidate_cache();
            }
            st.selected_asset = project.geometries.first().map(|g| g.id);
            if let Some(aid) = st.selected_asset {
                st.select_asset(project, aid);
            } else {
                st.reset_for_asset_switch();
            }
            st.set_status(format!("Deleted CAD document '{}'", pending.name));
            return true;
        }
        if !cancelled {
            st.pending_cad_delete = Some(pending);
        }
        return false;
    }

    let Some(pending) = st.pending_delete.take() else {
        return false;
    };
    let mut confirmed = false;
    let mut cancelled = false;
    let modal_title = format!("Delete '{}'?", pending.name);
    let closed = crate::app::detach::styled_modal(
        ctx,
        ("confirm_delete_geom", pending.asset_id),
        &modal_title,
        420.0,
        |ui| {
            let dark = ui.visuals().dark_mode;
            let n_comp = pending.usage.components.len();
            let n_prof = pending.usage.profile_assets.len();
            let n_conn = pending.usage.connection_count;
            if n_comp == 0 && n_prof == 0 && n_conn == 0 {
                ui.label("This geometry asset is unused and will be removed.");
            } else {
                ui.label(format!(
                    "Removing this asset will unbind {}, affect {}, and remove {}.",
                    crate::app::viewkit::plural(n_comp, "component"),
                    crate::app::viewkit::plural(n_prof, "referencing 3D asset"),
                    crate::app::viewkit::plural(n_conn, "connection")
                ));
                if !pending.usage.components.is_empty() {
                    let names: Vec<&str> = pending.usage.components.iter().take(5).map(|(_, n)| n.as_str()).collect();
                    let more = if n_comp > 5 { format!(" (+{} more)", n_comp - 5) } else { String::new() };
                    ui.label(RichText::new(format!("Components: {}{more}", names.join(", "))).small().weak());
                }
                if !pending.usage.profile_assets.is_empty() {
                    let names: Vec<&str> =
                        pending.usage.profile_assets.iter().take(5).map(|(_, n)| n.as_str()).collect();
                    ui.label(RichText::new(format!("3D profile assets: {}", names.join(", "))).small().weak());
                }
            }
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                let err_bg = theme::solid_error_bg(dark);
                let err_fg = theme::on_solid(err_bg);
                if ui.add(egui::Button::new(theme::semibold("Delete").color(err_fg)).fill(err_bg)).clicked() {
                    confirmed = true;
                }
                if ui.button("Cancel").clicked() || ui.input(|i| i.key_pressed(egui::Key::Escape)) {
                    cancelled = true;
                }
            });
        },
    );
    if closed {
        cancelled = true;
    }

    if confirmed {
        if let Some(report) = project.remove_geometry(pending.asset_id) {
            st.set_status(format!(
                "Deleted '{}': unbound {}, affected {}, pruned {}",
                report.name,
                crate::app::viewkit::plural(report.unbound_components, "component"),
                crate::app::viewkit::plural(report.affected_assets, "asset"),
                crate::app::viewkit::plural(report.pruned_connections, "connection")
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
